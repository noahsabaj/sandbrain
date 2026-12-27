using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>Fit a latent simulator from the player's own decisions. The held-out
/// trajectories are used for error measurements only.</summary>
public static partial class DiscoveryFit
{
    public sealed record Forecast( int Steps, int Examples, double Error, double Persistence, double WrongActions );
    public sealed record World( NeuralNet Encoder, NeuralNet Changes, NeuralNet Outcome, byte[][] Proposals,
        Forecast[] Errors, double OutcomeMse, double NullMse, double ReconstructionMse, double BlankMse );

    const int Batch = 256;
    delegate void Row( int index, Span<float> input, Span<float> target );
    static NeuralNet FitRows( Random rng, int[] sizes, int updates, int rows, Row get, float rate )
    {
        int input=sizes[0], output=sizes[^1];
        var fit=new BatchLearner(new NeuralNet(Plan.Usual(sizes),rng),Batch);
        var target=new float[Batch*output];
        for(int step=0;step<updates;step++)
        {
            for(int k=0;k<Batch;k++)
                get(rng.Next(rows),fit.Input.AsSpan(k*input,input),target.AsSpan(k*output,output));
            var p=fit.Predict(Batch);
            for(int j=0;j<target.Length;j++) fit.OutputGradient[j]=p[j]-target[j];
            fit.Update(rate*(1f-.85f*step/updates));
        }
        return fit.Snapshot();
    }

    sealed record Compressed( ExperienceStream Game, float[] Code );
    static Compressed Encode( ExperienceStream game, NeuralNet encoder )
    {
        int z=encoder.Decides.Total;
        var features=new float[game.Steps*z];
        var model=new Thinker(encoder);
        for(int j=0;j<game.Steps;j++)
        {
            game.Features.AsSpan(j*model.Input.Length,model.Input.Length).CopyTo(model.Input);
            var row=model.Think();
            for(int t=0;t<z;t++)features[j*z+t]=MathF.Tanh(row[t]);
        }
        return new(game,features);
    }
    static (int Game,int Offset)[] Positions( ExperienceStream[] source,int after )
        => source.SelectMany((g,i)=>Enumerable.Range(0,Math.Max(g.Steps-after,0)).Select(k=>(i,k))).ToArray();
    static void Describe( Span<float> row, int[] sizes, ReadOnlySpan<byte> choices )
    {
        row.Clear();
        int pos=0;
        for(int g=0;g<sizes.Length;g++)
        {
            row[pos+choices[g]]=1;
            pos+=sizes[g];
        }
    }

    // Learn a small dictionary of complete command sequences. Snap each
    // centroid to an actual sample for a feasible joint command in each step.
    static byte[][] Proposals( Random rng,ExperienceStream[] games,int[] sizes,int paths,int depth )
    {
        var slots=Positions(games,depth-1);
        int n=Math.Min(16000,slots.Length), dim=sizes.Sum(), groups=sizes.Length;
        if(n<paths*4) throw new ArgumentException("Insufficient control windows");
        int[] data=new int[n*depth*groups];
        byte[][] sample=new byte[n][];
        for(int i=0;i<n;i++)
        {
            var (g,t)=slots[rng.Next(slots.Length)];
            sample[i]=games[g].Choices.AsSpan(t*groups,depth*groups).ToArray();
            int cursor=0;
            for(int j=0;j<depth*groups;j++)
            {
                data[i*depth*groups+j]=cursor+sample[i][j];
                cursor+=sizes[j%groups];
            }
        }
        var centers=Enumerable.Range(0,paths).Select(_=>new float[depth*dim]).ToArray();
        var bucket=new int[n];
        var counts=new int[paths];
        var cost=new double[paths];
        for(int j=0;j<paths;j++)for(int t=0;t<depth*groups;t++)centers[j][data[j*depth*groups+t]]=1;
        var chosen=new int[paths];
        for(int iteration=0;iteration<16;iteration++)
        {
            var closest=Enumerable.Repeat(double.MaxValue,paths).ToArray();
            Array.Clear(counts);
            for(int k=0;k<paths;k++)cost[k]=centers[k].Sum(v=>(double)v*v);
            for(int i=0;i<n;i++)
            {
                double best=double.MaxValue;
                for(int k=0;k<paths;k++)
                {
                    double dist=cost[k];
                    for(int t=0;t<depth*groups;t++)dist-=2*centers[k][data[i*depth*groups+t]];
                    if(dist<best){best=dist;bucket[i]=k;}
                }
                int b=bucket[i];counts[b]++;
                if(best<closest[b]){closest[b]=best;chosen[b]=i;}
            }
            foreach(var c in centers)Array.Clear(c);
            for(int i=0;i<n;i++)
            {
                int k=bucket[i];
                for(int j=0;j<depth*groups;j++)centers[k][data[i*depth*groups+j]]+=1f/counts[k];
            }
            for(int k=0;k<paths;k++)if(counts[k]==0)
            {
                chosen[k]=rng.Next(n);
                for(int j=0;j<depth*groups;j++)centers[k][data[chosen[k]*depth*groups+j]]=1;
            }
        }
        return chosen.Select(i=>sample[i]).ToArray();
    }

    public static World LearnDynamics( NeuralNet actor, ExperienceStream[] fit, ExperienceStream[] held,
        int seed, int z=32, int paths=4, int depth=3, int steps=1200 )
    {
        int inputs=actor.Sees.Total, width=actor.Plan.Mind.Length, actions=actor.Decides.Total;
        var sizes=actor.Decides.Lengths;
        if (fit.Length<2 || held.Length<1 || z<2 || paths<2 || depth<1 || steps<1 ) throw new ArgumentException("Invalid study dimensions");
        foreach(var g in fit.Concat(held))g.Check(inputs,width,sizes);
        var rng=new Random(seed);
        var rows=Positions(fit,0);
        var compress=FitRows(rng,[width,z,width],steps,rows.Length,(i,x,y)=>{
            var (g,t)=rows[i];fit[g].Features.AsSpan(t*width,width).CopyTo(x);x.CopyTo(y);
        },.002f);
        var encoder=new NeuralNet([width,z],compress.GetParameters()[..((width+1)*z)]);
        var games=fit.Select(g=>Encode(g,encoder)).ToArray();
        var tests=held.Select(g=>Encode(g,encoder)).ToArray();
        var times=Positions(fit,1);
        var dynamics=FitRows(rng,[z+actions,64,z],steps*2,times.Length,(i,x,y)=>{
            var (g,t)=times[i];
            games[g].Code.AsSpan(t*z,z).CopyTo(x);
            Describe(x[z..],sizes,fit[g].Choices.AsSpan(t*sizes.Length,sizes.Length));
            for(int j=0;j<z;j++)y[j]=games[g].Code[(t+1)*z+j]-x[j];
        },.0025f);
        var outcome=FitRows(rng,[z,32,1],steps,rows.Length,(i,x,y)=>{
            var (g,t)=rows[i];games[g].Code.AsSpan(t*z,z).CopyTo(x);y[0]=fit[g].Result;
        },.0018f);
        var candidates=Proposals(rng,fit,sizes,paths,depth);
        var count=new int[depth];var mse=new double[depth];var frozen=new double[depth];var wrong=new double[depth];
        double val=0,nullVal=0,auto=0,blank=0;
        var change=new Thinker(dynamics);var judge=new Thinker(outcome);var ae=new Thinker(compress);
        float mean=fit.Average(g=>(float)g.Result);
        var state=new float[z];var placebo=new float[z];
        int used=0;
        foreach(var g in tests)for(int t=0;t<g.Game.Steps-1;t+=3)
        {
            used++;
            g.Game.Features.AsSpan(t*width,width).CopyTo(ae.Input);
            var predicted=ae.Think();
            for(int j=0;j<width;j++)
            {
                double d=predicted[j]-ae.Input[j];auto+=d*d;blank+=ae.Input[j]*ae.Input[j];
            }
            var initial=g.Code.AsSpan(t*z,z);
            initial.CopyTo(judge.Input);initial.CopyTo(state);initial.CopyTo(placebo);
            val+=Math.Pow(judge.Think()[0]-g.Game.Result,2);nullVal+=Math.Pow(mean-g.Game.Result,2);
            for(int h=0;h<depth && h+t+1<g.Game.Steps;h++)
            {
                count[h]++;
                var target=g.Code.AsSpan((t+h+1)*z,z);
                var alt=times[rng.Next(times.Length)];
                for(int arm=0;arm<2;arm++)
                {
                    var at=arm==0?state:placebo;
                    at.CopyTo(change.Input,0);
                    var move=arm==0?g.Game.Choices.AsSpan((t+h)*sizes.Length,sizes.Length):fit[alt.Game].Choices.AsSpan(alt.Offset*sizes.Length,sizes.Length);
                    Describe(change.Input.AsSpan(z),sizes,move);
                    var delta=change.Think();
                    for(int j=0;j<z;j++)
                    {
                        at[j]+=delta[j];
                        double d=at[j]-target[j];(arm==0?mse:wrong)[h]+=d*d;
                        if(arm==0)frozen[h]+=Math.Pow(initial[j]-target[j],2);
                    }
                }
            }
        }
        var errors=Enumerable.Range(0,depth).Select(i=>new Forecast(i+1,count[i],
            mse[i]/count[i]/z,frozen[i]/count[i]/z,wrong[i]/count[i]/z)).ToArray();
        return new(encoder,dynamics,outcome,candidates,errors,val/used,nullVal/used,auto/used/width,blank/used/width);
    }
}
