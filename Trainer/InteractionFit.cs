using System;
using System.Linq;
using System.Threading.Tasks;

namespace Sandbrain;

/// <summary>Alternating self and other representations and action groups in time order.
/// Opposing views are training targets, never required by the deployed player.</summary>
public sealed record PairedGame(int Turns,float[] States,byte[] Moves,int Result,bool Exploratory)
{
    internal ReadOnlySpan<float> At(int t,int n)=>States.AsSpan(t*2*n,2*n);
    internal ReadOnlySpan<byte> Act(int t,int side,int groups)=>Moves.AsSpan((2*t+side)*groups,groups);
    public void Check(int n,int[] groups)
    {
        if(Turns<2 || Result is <-1 or >1 || States.Length!=(long)Turns*2*n ||
           Moves.Length!=(long)Turns*2*groups.Length || groups.Length==0 ||
           !States.All(float.IsFinite))throw new ArgumentException("Invalid paired trajectory.");
        for(int i=0;i<Moves.Length;i++)if(Moves[i]>=groups[i%groups.Length])
            throw new ArgumentException("Invalid paired command.");
    }
}

public static partial class DiscoveryFit
{
    static void ClassGradient(ReadOnlySpan<float> scores,Span<float> grad,int[] groups,ReadOnlySpan<byte> choices)
    {
        int at=0;
        for(int j=0;j<groups.Length;j++)
        {
            Scores.ToChances(scores.Slice(at,groups[j]),grad.Slice(at,groups[j]));
            grad[at+choices[j]]-=1;at+=groups[j];
        }
    }

    public static InteractionModel LearnInteraction(NeuralNet encoder,int[] groups,PairedGame[] training,
        int seed,int updates=2400,int limit=24)
    {
        int n=encoder.Decides.Total,a=groups.Sum(),h=groups.Length;
        if(updates<1 || limit<2 || training.Length<2 || n<2)throw new ArgumentException("Need populated training data.");
        foreach(var g in training)g.Check(n,groups);
        var clean=training.Where(x=>!x.Exploratory).ToArray();
        if(clean.Length<2)throw new ArgumentException("Supply at least two regular games.");
        var beliefRng=new Random(seed^971735);
        var belief=FitRows(new Random(seed),[n,64,n],updates,clean.Length,(i,input,label)=>{
            var r=clean[i];var pair=r.At(beliefRng.Next(r.Turns),n);
            pair[..n].CopyTo(input);pair[n..].CopyTo(label);
        },.002f);
        NeuralNet Fit(int kind)
        {
            var rng=new Random(unchecked(seed*103+kind*497));
            int size=kind==0?3*n+1:kind==1?2*n:2*(n+a);
            int output=kind==0?a+1:kind==1?a:2*n;
            int steps=kind==2?updates*2:updates;
            var learner=new BatchLearner(new NeuralNet([size,kind==2?96:64,output],rng.Next()),Batch);
            var actual=new float[Batch*output];var real=new byte[h*Batch];
            var all=kind==0?clean:training;
            var guess=new Thinker(belief);
            for(int epoch=0;epoch<steps;epoch++)
            {
                for(int i=0;i<Batch;i++)
                {
                    var row=learner.Input.AsSpan(i*size,size);var target=actual.AsSpan(i*output,output);
                    int index=rng.Next(all.Length);
                    var g=all[index];int t=rng.Next(g.Turns-1);
                    var pair=g.At(t,n);
                    pair.CopyTo(row);
                    if(kind==0 || rng.Next(2)==0)
                    {
                        pair[..n].CopyTo(guess.Input);guess.Think().CopyTo(row[n..]);
                    }
                    if(kind==2)
                    {
                        Simulation.DescribeMove(row.Slice(2*n,a),groups,g.Act(t,0,h));
                        Simulation.DescribeMove(row[(2*n+a)..],groups,g.Act(t,1,h));
                        var next=g.At(t+1,n);
                        for(int k=0;k<next.Length;k++)target[k]=next[k]-row[k];
                    }
                    else
                    {
                        g.Act(t,kind,h).CopyTo(real.AsSpan(i*h));
                        if(kind==0)
                        {
                            int type=rng.Next(4);
                            int end=t+1+rng.Next(Math.Min(limit,g.Turns-1-t));
                            var future=g.At(end,n)[..n];
                            if(type==1)
                            {
                                var other=all[(index+1+rng.Next(all.Length-1))%all.Length];
                                future=other.At(rng.Next(other.Turns),n)[..n];
                            }
                            Simulation.Condition(row,row[..(2*n)],type==0?default:future);
                            target[^1]=type==0?-1:type==1?0:1;
                        }
                    }
                }
                var y=learner.Predict(Batch);
                for(int i=0;i<Batch;i++)
                {
                    var p=y.AsSpan(i*output,output);
                    var grad=learner.OutputGradient.AsSpan(i*output,output);
                    var target=actual.AsSpan(i*output,output);
                    if(kind==2)
                    {
                        for(int k=0;k<output;k++)grad[k]=p[k]-target[k];
                    }
                    else
                    {
                        if(kind==1 || target[^1]!=0)ClassGradient(p,grad,groups,real.AsSpan(i*h,h));
                        if(kind==0 && target[^1]>=0)grad[^1]=Scores.Probability(p[^1])-target[^1];
                    }
                }
                learner.Update((kind==2?.0023f:.003f)*(1-.90f*epoch/steps));
            }
            return learner.Snapshot();
        }
        var nets=new NeuralNet[3];
        Parallel.For(0,3,new ParallelOptions{MaxDegreeOfParallelism=3},k=>nets[k]=Fit(k));
        return new InteractionModel(encoder,belief,nets[0],nets[1],nets[2]);
    }
}
