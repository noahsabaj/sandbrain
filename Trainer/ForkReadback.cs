using System;
using System.Linq;
using V=Sandbrain.Kernel.V;

namespace Sandbrain;

sealed partial class GpuMaths
{
    /// <summary>Collect one shared observation per counterfactual group. Keep all
    /// sibling checks on the device. The mapped report is reused for every batch.</summary>
    internal sealed class ForkReadback : IDisposable
    {
        readonly GpuMaths owner;
        readonly Gpu.Memory buffer;
        readonly int paths,players,steps,stride,width,columns;
        readonly int[] horizons;
        readonly nint kernel;
        bool disposed;

        internal ForkReadback(GpuMaths source,int lanes,int branches,int length,int[] at)
        {
            if(lanes<=0 || lanes>source.most || branches<2 || lanes%branches!=0 || source.along!=length ||
               at.Length==0 || at.Any(d=>d<=0 || d>length) || source.MemorySize==0)
                throw new ArgumentException("Use complete groups and one recurrent stretch.");
            owner=source;source.KeepOrigins();source.SaveContexts=true;
            players=lanes;paths=branches;steps=length;horizons=at.ToArray();
            width=source.Width+source.MemorySize;
            columns=source.groups.Length;
            stride=columns+at.Length+3;
            elements=checked(width*(lanes/branches)+lanes*stride);
            buffer=source.gpu.Back(4L*elements);
            kernel=source.gpu.Program((this,"counterfactual summary"),8,Gpu.Tile,Build);
        }
        readonly int elements;
        internal long ByteCount=>4L*elements;
        internal ReadOnlySpan<float> Read()
        {
            if(disposed || !owner.SaveContexts || owner.DrawGroup!=paths || owner.Players!=players || owner.Steps!=steps)
                throw new InvalidOperationException("Different sampling configuration.");
            var list=owner.gpu.New();
            list.Run(kernel,(Gpu.Up(players)/Gpu.Tile,1,1),owner.seen.Address,owner.remembered.Address,
                owner.choices.Address,owner.values.Address,owner.rewards.Address,owner.ended.Address,
                owner.fresh.Address,buffer.Address);
            list.Start();owner.gpu.Wait();
            return buffer.As<float>()[..elements];
        }

        void Build(Kernel k)
        {
            int d=owner.Width,m=owner.MemorySize,each=steps+1;
            Everybody(k,players,(p,zero)=>{
                var source=p/paths*paths;var root=source*each;var row=p*each;
                var write=k.Given(7);
                var shared=p/paths*width;var addr=p*stride+players/paths*width;
                var one=k.Const("f32",1);
                var ok=k.Let(one);
                V Equal(V a,V b)=>(a-b).Is(0);
                V Byte(int i,V loc)=>k.Load("u8",k.Given(i),loc).As("u32");
                var reset=Byte(6,row);
                var valid=Equal(reset,Byte(6,root)) & Equal(k.Read(3,row),k.Read(3,root));
                ok.Now=valid.Or(one,zero);
                void SharedValue(V sample,V reference,V offset)
                {
                    ok.Now=Equal(sample,reference).Or(ok.Now,zero);
                    k.If((p%paths).Is(0),()=>k.Store(write,offset,sample));
                }
                k.Each(d,1,i=>SharedValue(k.Read(0,p*d+i),k.Read(0,source*d+i),shared+i));
                k.Each(m,1,i=>{
                    V At(V lane)=>reset.Is(0).Or(k.Read(1,(lane+players)*m+i),zero);
                    SharedValue(At(p),At(source),shared+d+i);
                });
                var duplicate=k.Let(one);
                for(int j=0;j<columns;j++)
                {
                    var x=Byte(2,row*columns+j);
                    duplicate.Now=Equal(x,Byte(2,root*columns+j)).Or(duplicate.Now,zero);
                    k.Store(write,addr+j,x.As("f32"));
                }
                var first=k.Let(zero);var reward=k.Let(zero);
                k.Each(steps,1,t=>{
                    var r=k.Read(4,row+t);var done=k.Read(5,row+t);
                    var same=Equal(r,k.Read(4,root+t)) & Equal(done,k.Read(5,root+t)) &
                        Equal(k.Read(3,row+t+1),k.Read(3,root+t+1));
                    ok.Now=duplicate.Now.Is(0).Or(ok.Now,same.Or(ok.Now,zero));
                    k.If(first.Now.Is(0),()=>{
                        ok.Now=r.Is(0).Or(ok.Now,(done.Is(1)&(r*r).Is(1)).Or(ok.Now,zero));
                        k.If(done.Is(1),()=>{
                            first.Now=(t+1).As("f32");reward.Now=r;
                        });
                    });
                });
                for(int i=0;i<horizons.Length;i++)
                    k.Store(write,addr+columns+i,k.Read(3,row+horizons[i]));
                k.Store(write,addr+(stride-3),first.Now);
                k.Store(write,addr+(stride-2),reward.Now);
                k.Store(write,addr+(stride-1),ok.Now);
            });
        }
        public void Dispose()
        {
            if(disposed)return;
            disposed=true;owner.gpu.Free(buffer);
        }
    }
}
