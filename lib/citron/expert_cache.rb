require_relative 'weights'

module Citron
  # Expert residency for GPUs where the expert tensors do not fit beside the
  # KV cache. Every routed expert slice lives in one host-visible pool buffer;
  # each layer additionally keeps a handful of the hottest experts resident in
  # the device arena behind an indirection map. A host-side LRU stamps the map
  # after every schedule; an eviction copies the slice pool -> arena and queues
  # it for upload at the head of the next submission. The device map is
  # authoritative, so owner/child graphs may keep divergent host mirrors.
  module ExpertCache
    SLOTS = Integer(ENV.fetch('CITRON_EXPERT_SLOTS', 8))
    MODE = ENV.fetch('CITRON_EXPERT_CACHE', 'auto')
    raise ArgumentError, 'CITRON_EXPERT_SLOTS must be 1..256' unless SLOTS.between?(1, 256)
    raise ArgumentError, "CITRON_EXPERT_CACHE must be auto, on or off" unless %w[auto on off].include?(MODE)

    EXPERT_KEYS = /\Ablk\.\d+\.ffn_(gate|up|down)_exps\.weight\z/

    class << self
      # GPU the next graphs will run on; Generation and the verifier set it
      # before any graph is constructed.
      attr_accessor :gpu_index

      def enabled?(model, capacity)
        @enabled ||= {}
        key = [model.object_id, capacity]
        @enabled.fetch(key) { @enabled[key] = decide(model, capacity) }
      end

      def decide(model, capacity)
        return false unless expert_model?(model)
        case MODE
        when 'on' then true
        when 'off' then false
        else
          vram = begin
            device_vram
          rescue StandardError
            nil
          end
          !vram.nil? && resident_bytes(model, capacity) > vram
        end
      end

      # The cache only serves the fused FFN geometry the decode kernels know.
      def expert_model?(model)
        meta = model.metadata
        meta['qwen4exp.embedding_length'] == 2048 &&
          meta['qwen4exp.expert_used_count'] == 8 &&
          meta['qwen4exp.expert_count'] == 256 &&
          meta['qwen4exp.hyper_connection.count'] == 4 &&
          model.tensors.key?('blk.0.ffn_gate_exps.weight') &&
          model.tensors.key?('blk.0.ffn_up_exps.weight') &&
          model.tensors.key?('blk.0.ffn_down_exps.weight')
      end

      def device_vram
        @vram ||= {}
        index = gpu_index
        @vram.fetch(index) { @vram[index] = Compute.device_vram(index) }
      end

      # Approximate resident footprint: every weight tensor plus the per-layer
      # KV cache, indexer pool and recurrent state. Scratch buffers and shared
      # workspace are excluded; the decision only has to be right near the
      # VRAM boundary.
      def resident_bytes(model, capacity)
        meta = model.metadata
        bytes = model.tensors.each_value.sum do |t|
          Weights.row_size(t) * t.dims.drop(1).reduce(1, :*)
        end
        blocks = meta['qwen4exp.attention.head_count_kv'] * meta['qwen4exp.attention.key_length'] / 32
        top_k = meta['qwen4exp.attention.indexer.top_k']
        ikey = meta['qwen4exp.attention.indexer.key_length']
        per_layer = if capacity > top_k
          # QSA: strided KV, pooled index cache and the rotation ring.
          capacity * (blocks / 2) * 17 + ((capacity + 3) / 4) * (ikey / 2) + 4 * ikey
        else
          capacity * blocks * 9
        end
        width = meta['qwen4exp.ssm.state_size']
        kh = meta['qwen4exp.ssm.group_count']
        vh = meta['qwen4exp.ssm.time_step_rank']
        channels = width * (2 * kh + vh)
        per_layer += 3 * channels + width * width * vh + width * vh
        layers = meta['qwen4exp.block_count'] - meta['qwen4exp.nextn_predict_layers']
        bytes + layers * per_layer
      end

      # Global pool layout: per layer ascending, within a layer gate, up,
      # down; every tensor is `expert_count` slices of expert_stride words,
      # tensors 64-byte aligned. Offsets are words; :total is bytes.
      def layout(model)
        @layouts ||= {}
        @layouts[model.object_id] ||= build_layout(model)
      end

      def build_layout(model)
        meta = model.metadata
        layers = meta.fetch('qwen4exp.block_count') - meta.fetch('qwen4exp.nextn_predict_layers')
        count = meta.fetch('qwen4exp.expert_count')
        per = {}
        offset = 0
        align = ->(w) { (w + 15) / 16 * 16 }
        layers.times do |i|
          tensors = %w[gate up down].map { |n| model.tensors.fetch("blk.#{i}.ffn_#{n}_exps.weight") }
          strides = tensors.map { |t| Weights.row_size(t) * t.dims[1] / 4 }
          gate = align.call(offset)
          up = align.call(gate + count * strides[0])
          down = align.call(up + count * strides[1])
          per[i] = {gate: gate, up: up, down: down, gs: strides[0], us: strides[1], ds: strides[2]}
          offset = align.call(down + count * strides[2])
        end
        {per: per, total: offset * 4}
      end
    end

    # Per-graph LRU bookkeeping. One manager instance per graph; the host
    # mirrors (map, slot owners, stamps) are only hints — a stale mirror
    # costs an extra copy, never correctness.
    class Manager
      def initialize(graph)
        @regions = graph.expert_regions.values.sort_by { |r| r[:layer] }
        @maps = {}
        @owners = {}
        @stamps = {}
        @counters = {}
        @regions.each do |r|
          @maps[r] = Array.new(256, -1)
          @owners[r] = Array.new(SLOTS, -1)
          @stamps[r] = Array.new(SLOTS, 0)
          @counters[r] = 0
        end
      end

      # Reads the expert ids the last schedule wrote and keeps the device
      # residency map in sync. Evicted slices are copied pool -> arena here
      # and queued for upload at the head of the next submission.
      def sync(ctx, arena)
        pool = Compute.pool(ctx)
        dirty = []
        @regions.each do |r|
          ids = arena[r[:ids] * 4, 256].unpack('L<64')
          sync_layer(r, ids, dirty)
        end
        return if dirty.empty?
        Compute.upload_ranges(ctx, dirty)
      end

      private

      def sync_layer(r, ids, dirty)
        map = @maps[r]
        owners = @owners[r]
        stamps = @stamps[r]
        counter = @counters[r]
        touched = false
        ids.each do |id|
          next if id >= 256
          slot = map[id]
          if slot
            stamps[slot] = counter
            counter += 1
            next
          end
          slot = (0...SLOTS).min_by { |s| stamps[s] }
          old = owners[slot]
          map[old] = -1 if old
          %w[gate up down].each do |name|
            stride = r[:"#{name}_words"]
            src = r[:"#{name}_pool"] + id * stride
            dst = r[:"#{name}_slot"] + slot * stride
            arena[dst * 4, stride * 4] = pool[src * 4, stride * 4]
            dirty << [dst * 4, stride * 4]
          end
          map[id] = slot
          owners[slot] = id
          stamps[slot] = counter
          counter += 1
          touched = true
        end
        @counters[r] = counter
        if touched
          # Mirror the host-side residency map into staging so the device map
          # the next run's shaders read matches the LRU state.
          arena[r[:map] * 4, 1024] = map.pack('L<256')
          dirty << [r[:map] * 4, 1024]
        end
      end
    end
  end
end