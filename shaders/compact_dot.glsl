#ifndef WEIGHT_DATA
#include "private_words.glsl"
#define WEIGHT_DATA(x) private_words[x]
#endif
// GGUF block offsets are relative to the tensor (or selected expert).
// Blocks are 16-bit aligned even when their size is not a multiple of four.
const uint G_Q8=8, G_Q2=10, G_Q3=11, G_Q4=12, G_Q5=13, G_Q6=14;
const uint G_IQ2XXS=16, G_IQ2XS=17, G_IQ3XXS=18, G_IQ1S=19;
const uint G_IQ3S=21, G_IQ2S=22, G_IQ4XS=23, G_IQ1M=29;

uint gg_byte(uint base,uint off) { return (WEIGHT_DATA(base+off/4)>>(8*(off%4)))&255; }
uint gg_half(uint base,uint off) { return (WEIGHT_DATA(base+off/4)>>(8*(off%4)))&65535; }
uint gg_word(uint base,uint off) {
    uint a=WEIGHT_DATA(base+off/4);
    if((off&2)==0) return a;
    return (a>>16)|(WEIGHT_DATA(base+off/4+1)<<16);
}
// Adjacent lanes read consecutive words from a quant plane. One scale d
// serves eight lanes. Narrow metadata retains its checkpoint bit width.
struct QuantBlock {
    uint codes[8];
    vec2 factors;
    float d;
    vec2 mins;
};

void load_grid(uint weight,uint fmt,uint idx,out QuantBlock block) {
    uint size=fmt==G_IQ2XXS ? 66 : fmt==G_IQ2XS ? 74 : fmt==G_IQ3XXS ? 98 : fmt==G_IQ3S ? 110 : 82;
    bool three=fmt==G_IQ3S || fmt==G_IQ3XXS;
    uint tile=weight+(idx/32)*size,lane=idx%32;
    uint meta=tile+(three ? 96 : 64);
    uint lo=WEIGHT_DATA(tile+lane), signs=WEIGHT_DATA(tile+32+lane),hi=three ? WEIGHT_DATA(tile+64+lane) : 0;
    uint header=gg_half(meta,2*(lane/8)),grid;
    if(fmt==G_IQ3S || fmt==G_IQ2S) {
        uint sc=three ? (gg_byte(meta,40+lane/2)>>(4*(lane%2)))&15 : gg_byte(meta,40+lane);
        header|=(sc<<16)|(gg_byte(meta,8+lane)<<24);
        grid=three ? IQ3_S : 8;
    } else {
        uint extra=(((signs>>7)&0x01010101u)*0x01020408u)>>24;
        signs&=0x7f7f7f7fu;
        uint parity=signs^(signs>>4);
        parity^=parity>>2;
        parity^=parity>>1;
        signs|=(parity&0x01010101u)<<7;
        if(fmt==G_IQ2XS) {
            extra=(extra|(extra<<2))&0x33;
            extra=(extra|(extra<<1))&0x55;
            header|=(extra<<24)|(gg_byte(meta,8+lane)<<16);
            grid=7;
        } else {
            header|=extra*0x110000;
            grid=three ? IQ3_XXS : IQ2;
        }
    }
    [[unroll]] for(uint j=0;j<4;j++) {
        uvec2 pair=grid_octet(grid,header,signs,lo,hi,j);
        block.codes[2*j]=pair.x;
        block.codes[2*j+1]=pair.y;
    }
    block.d=unpackHalf2x16(header).x;
    uint sc=(header>>16)&15;
    if(fmt==G_IQ3S) block.factors.x=float(1+2*sc);
    else block.factors=vec2(sc,(header>>20)&15)+0.5;
}

// The original dot kernels consume per-group scales rounded to binary16
// with ties to even. Vulkan permits other rounding modes for packHalf2x16.
vec2 half_round(vec2 values) {
    uvec2 bits=floatBitsToUint(values);
    uvec2 rounded=(bits+4095u+((bits>>13)&1u))&0xffffe000u;
    vec2 normal=uintBitsToFloat(rounded);
    normal=mix(normal,sign(values)*uintBitsToFloat(0x7f800000u),greaterThan(abs(normal),vec2(65504)));
    return mix(normal,roundEven(values*16777216.0)*(1.0/16777216.0),lessThan(abs(values),vec2(1.0/16384.0)));
}

void load_iq1(uint base,uint fmt,uint idx,out QuantBlock block) {
    bool medium=fmt==G_IQ1M;
    uint b=(idx/8)*(medium ? 56 : 50),g=idx%8;
    uint lows=gg_word(base,b+(medium ? 0 : 2)+4*g);
    uint highs=gg_half(base,b+(medium ? 32 : 34)+2*g);
    uint d,sc;
    if(medium) {
        uint a=gg_word(base,b+48),z=gg_word(base,b+52);
        d=((a>>12)&15)|((a>>24)&240)|((z>>4)&3840)|((z>>16)&61440);
        sc=gg_half(base,b+48+2*(g/2))>>(6*(g%2));
    } else {
        d=gg_half(base,b);
        sc=((highs>>12)&7)*9;
    }

    [[unroll]] for(uint j=0;j<4;j++) {
        uint code=((lows>>(8*j))&255)|(((highs>>((medium ? 4 : 3)*j))&7)<<8);
        uint table=p.tables+4352+2*code;
        bool negative=((highs>>(medium ? 4*j+3 : 15))&1)!=0;
        [[unroll]] for(uint i=0;i<2;i++) {
            uint v=(w[table+i]<<3)&0xf8f8f8f8u;
            block.codes[2*j+i]=negative ? ((v^0x80808080u)-0x01010101u)^0x80808080u : v|0x01010101u;
        }
    }
    vec2 factors=vec2(1+2*(sc&7),1+2*((sc>>3)&7));
    block.factors=half_round(unpackHalf2x16(d).x*0.125*factors);
}

// Each lookup returns four signed IQ4_NL levels packed for one integer dot.
uint iq4_levels(uint nibbles) {
    const uvec4 lut=uvec4(0xbfad9881u,0xf6eaddcfu,0x26190d01u,0x71594535u);
    uint levels=0;
    [[unroll]] for(uint i=0;i<4;i++) {
        uint k=(nibbles>>(8*i))&15;
        levels|=((lut[k/4]>>(8*(k%4)))&255)<<(8*i);
    }
    return levels;
}

void load_quant_block(uint base,uint fmt,uint idx,out QuantBlock block) {
    if(fmt==G_IQ1M || fmt==G_IQ1S) { load_iq1(base,fmt,idx,block); return; }
    if(fmt>=G_IQ2XXS && fmt!=G_IQ4XS) { load_grid(base,fmt,idx,block); return; }
    if(fmt==G_Q8) {
        uint b=base+(idx/32)*272,lane=idx%32;
        [[unroll]] for(uint j=0;j<8;j++) block.codes[j]=WEIGHT_DATA(b+lane+32*j);
        block.d=unpackHalf2x16(gg_half(b+256,2*lane)).x;
        return;
    }
    uint g=idx%8;
    if(fmt==G_IQ4XS) {
        uint b=base+(idx/32)*136,lane=idx%32,meta=b+128+2*(lane/8);
        uint sc=((gg_byte(meta,4+g/2)>>(4*(g%2)))&15)|(((gg_half(meta,2)>>(2*g))&3)<<4);
        [[unroll]] for(uint j=0;j<4;j++) {
            uint v=WEIGHT_DATA(b+32*j+lane);
            block.codes[j]=iq4_levels(v);
            block.codes[j+4]=iq4_levels(v>>4);
        }
        block.d=unpackHalf2x16(WEIGHT_DATA(meta)).x*float(int(sc)-32);
        return;
    }
    if(fmt==G_Q4 || fmt==G_Q5) {
        bool five=fmt==G_Q5;
        uint b=base+(idx/32)*(five ? 176 : 144),lane=idx%32;
        uint meta=b+(five ? 160 : 128)+4*(lane/8);
        uint s=gg_byte(meta,4+g),m=gg_byte(meta,8+g);
        if(g<4) { s&=63; m&=63; }
        else {
            uint extra=m;
            m=(extra>>4)|((s>>6)<<4);
            s=(extra&15)|((gg_byte(meta,g)>>6)<<4);
        }
        block.factors=half_round(unpackHalf2x16(WEIGHT_DATA(meta))*vec2(s,-int(m)));
        [[unroll]] for(uint j=0;j<8;j++) {
            uint v=(WEIGHT_DATA(b+32*(j/2)+lane)>>(4*(j%2)))&0x0f0f0f0fu;
            if(five) v|=((WEIGHT_DATA(b+128+lane)>>j)&0x01010101u)<<4;
            block.codes[j]=v;
        }
        return;
    }
    uint b=(idx/8)*(fmt==G_Q3 ? 110 : 84);
    uint lane=idx%32,tile=base+(idx/32)*210;
    vec2 factors,mins=vec2(0);
    [[unroll]] for(uint h=0;h<2;h++) {
        uint k=2*g+h;
        if(fmt==G_Q6) {
            int s=bitfieldExtract(int(gg_byte(tile+192,2*lane+h)),0,8);
            factors[h]=unpackHalf2x16(gg_half(tile+208,2*(lane/8))).x*s;
        } else if(fmt==G_Q3) {
            uint s=((gg_byte(base,b+96+k%8)>>(4*(k/8)))&15)|(((gg_byte(base,b+104+k%4)>>(2*(k/4)))&3)<<4);
            factors[h]=unpackHalf2x16(gg_half(base,b+108)).x*(int(s)-32);
        } else {
            uint s=gg_byte(base,b+k);
            factors[h]=unpackHalf2x16(gg_half(base,b+80)).x*(s&15);
            mins[h]=-unpackHalf2x16(gg_half(base,b+82)).x*(s>>4);
        }
        [[unroll]] for(uint j=0;j<4;j++) {
            uint pos=16*h+4*j,v;
            if(fmt==G_Q6) {
                uint lo=(WEIGHT_DATA(tile+32*(2*h+j/2)+lane)>>(4*(j%2)))&0x0f0f0f0fu;
                uint hi=(WEIGHT_DATA(tile+128+32*h+lane)>>(2*j))&0x03030303u;
                v=(((lo|(hi<<4))|0x80808080u)-0x20202020u)^0x80808080u;
            } else {
                v=(gg_word(base,b+(fmt==G_Q3 ? 32 : 16)+32*(g/4)+pos)>>(2*(g%4)))&0x03030303u;
                if(fmt==G_Q3) {
                    uint neg=((~gg_word(base,b+pos)>>g)&0x01010101u)<<2;
                    v=((v|0x80808080u)-neg)^0x80808080u;
                }
            }
            block.codes[4*h+j]=v;
        }
    }
    block.factors=half_round(factors);
    if(fmt==G_Q2) block.mins=half_round(mins);
}

float finish_quant_dot(QuantBlock block,uint fmt,float scale,ivec2 sums,ivec2 xsums,int activation_sum) {
    int total=sums.x+sums.y;
    if(fmt==G_Q8 || fmt==G_IQ4XS) return scale*block.d*float(total);
    if(fmt==G_Q4 || fmt==G_Q5) return scale*dot(block.factors,vec2(total,activation_sum));
    if(fmt==G_IQ3S) return block.d*scale*block.factors.x*float(total);
    if(fmt==G_IQ3XXS) return block.d*scale*block.factors.x*0.5*float(total);
    if(fmt==G_IQ2XXS || fmt==G_IQ2XS || fmt==G_IQ2S)
        return block.d*scale*0.25*dot(vec2(sums),block.factors);
    if(fmt==G_Q2)
        return scale*(dot(vec2(block.factors.x,block.mins.x),vec2(sums.x,xsums.x))+
                      dot(vec2(block.factors.y,block.mins.y),vec2(sums.y,xsums.y)));
    return scale*dot(block.factors,vec2(sums));
}

float quant_dot(QuantBlock block,uint fmt,uint q,float scale) {
    ivec2 sums=ivec2(0),xsums=ivec2(0);
    [[unroll]] for(uint h=0;h<2;h++) {
        [[unroll]] for(uint j=0;j<4;j++) {
            int x=int(w[q+1+4*h+j]);
            sums[h]+=dotPacked4x8EXT(int(block.codes[4*h+j]),x);
            if(fmt==G_Q2) xsums[h]+=dotPacked4x8EXT(0x01010101,x);
        }
    }
    return finish_quant_dot(block,fmt,scale,sums,xsums,(fmt==G_Q4 || fmt==G_Q5) ? int(w[q+9]) : 0);
}

float compact_dot(uint base,uint fmt,uint idx,uint q,float scale) {
    QuantBlock block;
    load_quant_block(base,fmt,idx,block);
    return quant_dot(block,fmt,q,scale);
}
