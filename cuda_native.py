"""CUDA driver backend for NVIDIA Windows systems without a CUDA build of PyTorch.
Convolutions, their input/weight gradients and AdamW parameter updates run on the device.
Other autograd operators operate on host tensors. PTX is compiled by the installed driver.
"""
import ctypes as ct
import numpy as np
import torch
from torch import nn

def conv_ptx(name):
    params=['n','ci','ih','iw','co','oh','ow','k','s','p','size']
    # Axis conventions: forward -> NCHW output, dx -> NCHW input, dw -> OIHW.
    pre={
      'forward':('ow oh co','ci k k'),
      'dx':('iw ih ci','co k k'),
      'dw':('k k ci','n oh ow')
    }
    shape,loops=pre[name]
    regs={p:f'%r{i+1}' for i,p in enumerate(params)}
    def emit(src):
        for p in sorted(regs,key=len,reverse=True):src=src.replace('@'+p,regs[p])
        return src
    def idx(dest,ids,dims):
        a,b,c,d=ids
        return f'mad.lo.s32 {dest},{a},{dims[0]},{b}; mad.lo.s32 {dest},{dest},{dims[1]},{c}; mad.lo.s32 {dest},{dest},{dims[2]},{d};'
    # Coordinates flattened from the output index, ordered from outer to inner.
    dec=''
    for reg,dim in zip(['%r20','%r21','%r22'],shape.split()):
        dec+=f'rem.u32 {reg},%r19,@{dim}; div.u32 %r19,%r19,@{dim};\n'
    # r30 outer loop, r31 middle, r32 inner
    if name=='forward':
        coords='mad.lo.s32 %r33,%r21,@s,%r31; sub.s32 %r33,%r33,@p; mad.lo.s32 %r34,%r20,@s,%r32; sub.s32 %r34,%r34,@p;'
        bounds='setp.ge.u32 %p1,%r33,@ih; @%p1 bra skip; setp.ge.u32 %p1,%r34,@iw; @%p1 bra skip;'
        ai=idx('%r35',['%r19','%r30','%r33','%r34'],['@ci','@ih','@iw'])
        bi=idx('%r36',['%r22','%r30','%r31','%r32'],['@ci','@k','@k'])
    elif name=='dx':
        coords='add.s32 %r33,%r21,@p; sub.s32 %r33,%r33,%r31; add.s32 %r34,%r20,@p; sub.s32 %r34,%r34,%r32;'
        bounds='setp.lt.s32 %p1,%r33,0; @%p1 bra skip; setp.lt.s32 %p1,%r34,0; @%p1 bra skip; rem.u32 %r37,%r33,@s; rem.u32 %r38,%r34,@s; or.b32 %r37,%r37,%r38; setp.ne.u32 %p1,%r37,0; @%p1 bra skip; div.u32 %r33,%r33,@s; div.u32 %r34,%r34,@s; setp.ge.u32 %p1,%r33,@oh; @%p1 bra skip; setp.ge.u32 %p1,%r34,@ow; @%p1 bra skip;'
        ai=idx('%r35',['%r19','%r30','%r33','%r34'],['@co','@oh','@ow'])
        bi=idx('%r36',['%r30','%r22','%r31','%r32'],['@ci','@k','@k'])
    else:
        coords='mad.lo.s32 %r33,%r31,@s,%r21; sub.s32 %r33,%r33,@p; mad.lo.s32 %r34,%r32,@s,%r20; sub.s32 %r34,%r34,@p;'
        bounds='setp.ge.u32 %p1,%r33,@ih; @%p1 bra skip; setp.ge.u32 %p1,%r34,@iw; @%p1 bra skip;'
        ai=idx('%r35',['%r30','%r22','%r33','%r34'],['@ci','@ih','@iw'])
        bi=idx('%r36',['%r30','%r19','%r31','%r32'],['@co','@oh','@ow'])
    signature=', '.join('.param .u64 '+v for v in ['A','B','C'])+', '+', '.join('.param .u32 '+v for v in params)
    loads=' '.join(f'ld.param.u32 {regs[v]}, [{v}];' for v in params)
    l0,l1,l2=loops.split()
    return emit(f'''
.visible .entry {name}({signature}) {{
.reg .pred %p<3>; .reg .b32 %r<42>; .reg .b64 %d<9>; .reg .f32 %f<4>;
ld.param.u64 %d1,[A]; ld.param.u64 %d2,[B]; ld.param.u64 %d3,[C]; {loads}
mov.u32 %r15,%ctaid.x; mov.u32 %r16,%ntid.x; mov.u32 %r17,%tid.x;
mad.lo.s32 %r18,%r15,%r16,%r17; setp.ge.u32 %p0,%r18,@size; @%p0 bra done;
mov.u32 %r19,%r18; {dec} mov.f32 %f0,0f00000000; mov.u32 %r30,0;
outer: mov.u32 %r31,0;
middle: mov.u32 %r32,0;
inner: {coords} {bounds} {ai} {bi}
mul.wide.u32 %d4,%r35,4; add.u64 %d4,%d4,%d1; ld.global.f32 %f1,[%d4];
mul.wide.u32 %d5,%r36,4; add.u64 %d5,%d5,%d2; ld.global.f32 %f2,[%d5];
fma.rn.f32 %f0,%f1,%f2,%f0;
skip: add.u32 %r32,%r32,1;setp.lt.u32 %p1,%r32,@{l2}; @%p1 bra inner;
add.u32 %r31,%r31,1;setp.lt.u32 %p1,%r31,@{l1}; @%p1 bra middle;
add.u32 %r30,%r30,1;setp.lt.u32 %p1,%r30,@{l0}; @%p1 bra outer;
mul.wide.u32 %d6,%r18,4;add.u64 %d6,%d6,%d3;st.global.f32 [%d6],%f0;
done: ret;
}}
''')

ADAM="""
.visible .entry adam(.param .u64 W,.param .u64 G,.param .u64 M,.param .u64 V,.param .u32 N,.param .f32 LR,.param .f32 C1,.param .f32 C2) {
.reg .pred %p; .reg .b32 %r<6>; .reg .b64 %d<7>; .reg .f32 %f<16>;
mov.u32 %r0,%ctaid.x;mov.u32 %r1,%ntid.x;mov.u32 %r2,%tid.x;mad.lo.u32 %r3,%r0,%r1,%r2;ld.param.u32 %r4,[N];setp.ge.u32 %p,%r3,%r4;@%p bra done;
mul.wide.u32 %d0,%r3,4; ld.param.u64 %d1,[W];ld.param.u64 %d2,[G];ld.param.u64 %d3,[M];ld.param.u64 %d4,[V];
add.u64 %d1,%d1,%d0;add.u64 %d2,%d2,%d0;add.u64 %d3,%d3,%d0;add.u64 %d4,%d4,%d0;
ld.global.f32 %f1,[%d1];ld.global.f32 %f2,[%d2];ld.global.f32 %f3,[%d3];ld.global.f32 %f4,[%d4];
mul.f32 %f3,%f3,0f3f666666; fma.rn.f32 %f3,%f2,0f3dcccccd,%f3;
mul.f32 %f5,%f2,%f2;mul.f32 %f4,%f4,0f3f7fbe77;fma.rn.f32 %f4,%f5,0f3a83126f,%f4;
ld.param.f32 %f6,[LR];ld.param.f32 %f7,[C1];ld.param.f32 %f8,[C2];
mul.f32 %f9,%f3,%f7;mul.f32 %f10,%f4,%f8;sqrt.rn.f32 %f10,%f10;add.f32 %f10,%f10,0f322bcc77;div.rn.f32 %f11,%f9,%f10;fma.rn.f32 %f11,%f1,0f399d4952,%f11;
mul.f32 %f11,%f11,%f6;sub.f32 %f1,%f1,%f11;st.global.f32 [%d1],%f1;st.global.f32 [%d3],%f3;st.global.f32 [%d4],%f4;
done: ret;}
"""

class Driver:
    def __init__(self):
        self.lib=ct.WinDLL('nvcuda.dll')
        self.check(self.lib.cuInit(0))
        self.ctx=ct.c_void_p();self.check(self.lib.cuCtxCreate_v2(ct.byref(self.ctx),0,0))
        self.module=ct.c_void_p()
        code='.version 6.0\n.target sm_50\n.address_size 64\n'+''.join(conv_ptx(n) for n in ('forward','dx','dw'))+ADAM
        self.check(self.lib.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(code.encode())))
        self.kernels={}
        for n in ('forward','dx','dw','adam'):
            f=ct.c_void_p();self.check(self.lib.cuModuleGetFunction(ct.byref(f),self.module,n.encode()));self.kernels[n]=f
    def check(self,r):
        if r:
            msg=ct.c_char_p();self.lib.cuGetErrorString(r,ct.byref(msg));raise RuntimeError(f'CUDA error {r}: {msg.value}')
    def compute(self,name,arrays,output_shapes,ints,floats=(),return_inputs=()):
        self.check(self.lib.cuCtxSetCurrent(self.ctx));ptrs=[]
        try:
            for arr in [*arrays,*[np.empty(s,np.float32) for s in output_shapes]]:
                addr=ct.c_uint64()
                self.check(self.lib.cuMemAlloc_v2(ct.byref(addr),ct.c_size_t(arr.nbytes)));ptrs.append(addr)
                if len(ptrs)<=len(arrays):
                    self.check(self.lib.cuMemcpyHtoD_v2(addr,ct.c_void_p(arr.ctypes.data),ct.c_size_t(arr.nbytes)))
            args=[*ptrs,*map(ct.c_uint,ints),*map(ct.c_float,floats)]
            params=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
            count=ints[-1];self.check(self.lib.cuLaunchKernel(self.kernels[name],(count+127)//128,1,1,128,1,1,0,None,params,None))
            out=[]
            for index,shape in [*((len(arrays)+j,s) for j,s in enumerate(output_shapes)),*((j,arrays[j].shape) for j in return_inputs)]:
                arr=np.empty(shape,np.float32);self.check(self.lib.cuMemcpyDtoH_v2(ct.c_void_p(arr.ctypes.data),ptrs[index],ct.c_size_t(arr.nbytes)));out.append(arr)
            return out
        finally:
            for ptr in ptrs:self.lib.cuMemFree_v2(ptr)

def array(t):return t.detach().contiguous().numpy()
class NativeConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,stride,pad,driver):
        a,b=array(x),array(w);n,ci,ih,iw=a.shape;co,_,k,_=b.shape
        oh=(ih+2*pad-k)//stride+1;ow=(iw+2*pad-k)//stride+1
        dims=[n,ci,ih,iw,co,oh,ow,k,stride,pad]
        ctx.dims=dims;ctx.driver=driver;ctx.save_for_backward(x,w)
        return torch.from_numpy(driver.compute('forward',[a,b],[(n,co,oh,ow)],dims+[n*co*oh*ow])[0])
    @staticmethod
    def backward(ctx,dy):
        x,w=ctx.saved_tensors;a,b,g=array(x),array(w),array(dy)
        dx=None
        if ctx.needs_input_grad[0]:dx=torch.from_numpy(ctx.driver.compute('dx',[g,b],[a.shape],ctx.dims+[a.size])[0])
        dw=torch.from_numpy(ctx.driver.compute('dw',[a,g],[b.shape],ctx.dims+[b.size])[0])
        return dx,dw,None,None,None

def attach(model,driver):
    from types import MethodType
    def forward(layer,x):
        y=NativeConv.apply(x,layer.weight,layer.stride[0],layer.padding[0],driver)
        return y if layer.bias is None else y+layer.bias.view(1,-1,1,1)
    for layer in model.modules():
        if isinstance(layer,nn.Conv2d):layer.forward=MethodType(forward,layer)

class DeviceAdam:
    def __init__(self,model,driver):
        self.params=list(model.parameters());self.driver=driver;self.step_number=0
        n=sum(p.numel() for p in self.params);self.m=np.zeros(n,np.float32);self.v=self.m.copy()
    def step(self,lr):
        self.step_number+=1;t=self.step_number
        w=torch.nn.utils.parameters_to_vector(self.params).detach().numpy()
        g=np.concatenate([array(p.grad).reshape(-1) for p in self.params])
        w,self.m,self.v=self.driver.compute('adam',[w,g,self.m,self.v],[],[w.size],[lr,1/(1-.9**t),1/(1-.999**t)],(0,2,3))
        with torch.no_grad():torch.nn.utils.vector_to_parameters(torch.from_numpy(w),self.params)

