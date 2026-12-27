using System;
using System.Linq;

namespace Sandbrain;

public static partial class DiscoveryFit
{
    /// <summary>Observed latent trajectories from a common starting position.
    /// Futures are indexed by command sequence, then step, then latent dimension.</summary>
    public sealed record Experiment(float[] Start,float[][] Futures);

    // Use a single copy of both trainable layers. The identity readout exists
    // only to differentiate through all the intervening states via BatchLearner.
    internal static BatchLearner Unroll(NeuralNet changes,int depth,int capacity)
    {
        int dim=changes.Decides.Total, commands=changes.Sees.Total-dim;
        var graph=new Plan(dim+depth*commands,"shared rollout");
        Block? down=null, up=null;
        var state=graph.Seen[..dim];
        var trace=new Block[depth];
        for(int t=0;t<depth;t++)
        {
            var command=graph.Seen.Slice(dim+t*commands,commands);
            var hidden=graph.Layer([state,command],changes.Layers[0].To,down);
            var delta=graph.Layer(graph.Tanh(hidden),dim,up);
            down??=hidden;up??=delta;
            trace[t]=state=graph.Add(state,delta);
        }
        int width=depth*dim;
        graph.Layer(graph.Join(trace),width);
        var weights=changes.GetParameters();
        int offset=weights.Length;
        Array.Resize(ref weights,checked(offset+(width+1)*width));
        for(int i=0;i<width;i++)weights[offset+i*(width+1)]=1f;
        return new BatchLearner(new NeuralNet(graph,weights),capacity);
    }

    /// <summary>Calibrate a shared residual simulator by replaying alternatives
    /// from the same state. Penalize both absolute error and error in the difference
    /// between alternatives. Never fit on outcomes from the evaluation roster.</summary>
    public static NeuralNet Calibrate(NeuralNet changes,int[] sizes,byte[][] codes,
        Experiment[] samples,int steps,int seed,float contrast=.6f)
    {
        int paths=codes.Length,dim=changes.Decides.Total,actions=sizes.Sum();
        if(sizes.Length==0 || sizes.Any(v=>v<1) || paths<2 || paths>Batch || codes[0].Length==0 ||
           codes[0].Length%sizes.Length!=0 || codes.Any(c=>c.Length!=codes[0].Length) ||
           samples.Length<2 || steps<1 || !(contrast>=0 && contrast<=1) ||
           changes.Sees.Total!=dim+actions || changes.Layers.Length!=2 || changes.Middle!=null ||
           changes.Plan.ToString()!=Plan.Usual([dim+actions,changes.Layers[0].To,dim]).ToString())
            throw new ArgumentException("Inconsistent paired experiments.");
        int depth=codes[0].Length/sizes.Length,width=depth*dim;
        foreach(var ex in samples)
            if(ex.Start.Length!=dim || ex.Futures.Length!=paths ||
               ex.Futures.Any(x=>x.Length!=width || !x.All(float.IsFinite)) || !ex.Start.All(float.IsFinite))
                throw new ArgumentException("Need a complete trajectory for each candidate.");
        int groups=Batch/paths,n=groups*paths;
        var solver=Unroll(changes,depth,n);
        for(int b=0;b<n;b++)
        {
            var seq=codes[b%paths];
            for(int t=0;t<seq.Length;t++)if(seq[t]>=sizes[t%sizes.Length])throw new ArgumentException("Bad control.");
            for(int t=0;t<depth;t++)
                Simulation.DescribeMove(solver.Input.AsSpan(b*solver.Inputs+dim+t*actions,actions),sizes,
                    seq.AsSpan(t*sizes.Length,sizes.Length));
        }
        var target=new float[n*width];
        int count=changes.GetParameters().Length;
        var random=new Random(seed);
        for(int epoch=0;epoch<steps;epoch++)
        {
            for(int i=0;i<n;i+=paths)
            {
                var ex=samples[random.Next(samples.Length)];
                for(int j=0;j<paths;j++)
                {
                    ex.Start.CopyTo(solver.Input,(i+j)*solver.Inputs);
                    ex.Futures[j].CopyTo(target,(i+j)*width);
                }
            }
            var y=solver.Predict(n);
            for(int i=0;i<n;i+=paths)for(int k=0;k<width;k++)
            {
                float mean=0;
                for(int j=i;j<i+paths;j++)mean+=y[j*width+k]-target[j*width+k];
                for(int j=i;j<i+paths;j++)
                    solver.OutputGradient[j*width+k]=(y[j*width+k]-target[j*width+k]-contrast*mean/paths)/depth;
            }
            solver.UpdatePrefix(count,.001f*(1f-.9f*epoch/steps));
        }
        return new NeuralNet(changes.Plan,solver.Net.Parameters[..count]);
    }
}
