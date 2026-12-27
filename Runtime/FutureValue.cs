using System;
using System.Linq;

namespace Sandbrain;

/// <summary>The command-only variant is a control for valuing imagined
/// consequences. All paths share the same scoring function and public context.</summary>
public enum Evidence { Trajectory, Immediate, Command }

public sealed record FutureValue(NeuralNet Scorer,Evidence Input,float Margin)
{
    internal void Validate(int n,int[] groups)
    {
        int actions=groups.Sum();
        if(Scorer.Sees.Total!=2*n+actions+Math.Max(4*n,actions) || Scorer.Decides.Total!=1 ||
           Scorer.Remembers!=0 || Scorer.Middle!=null || !float.IsFinite(Margin) || Margin<0 ||
           (Input!=Evidence.Trajectory && Input!=Evidence.Command && Input!=Evidence.Immediate))
            throw new ArgumentException("Incompatible evaluator or margin.");
    }

    // The prior is a shared distribution, never the probability of a
    // particular candidate. No actor, seat, rival or branch index is encoded.
    internal static void Context(Span<float> target,ReadOnlySpan<float> position,
        ReadOnlySpan<float> logits,int[] heads)
    {
        position.CopyTo(target);int at=0;
        foreach(int size in heads)
        {
            Scores.ToChances(logits.Slice(at,size),target.Slice(position.Length+at,size));
            at+=size;
        }
    }
    internal static void Features(Span<float> target,Evidence kind,int[] heads,
        ReadOnlySpan<byte> first,ReadOnlySpan<float> prediction)
    {
        target.Clear();
        if(kind==Evidence.Command)Simulation.DescribeMove(target,heads,first);
        else
        {
            int size=kind==Evidence.Immediate?prediction.Length/2:prediction.Length;
            prediction[..size].CopyTo(target);
        }
    }
    internal static int Decide(ReadOnlySpan<float> values,float minimum)
    {
        int best=0;
        for(int i=1;i<values.Length;i++)if(values[i]>values[best])best=i;
        return values[best]-values[0]>minimum?best:0;
    }
}
public sealed partial class Imagining
{
    readonly FutureValue evaluator;
    readonly Thinker estimate;
    float ScoreFutures(ReadOnlySpan<float> scores)
    {
        int context=2*n+scores.Length;
        FutureValue.Context(estimate.Input,Position,scores,groups);
        for(int b=0;b<paths;b++)
        {
            int index=mode==Thinking.SwapForecasts?(b+1)%paths:b;
            var trace=forecast.AsSpan(index*4*n,4*n);
            FutureValue.Features(estimate.Input.AsSpan(context),evaluator.Input,groups,
                starts.AsSpan(b*groups.Length,groups.Length),trace);
            if(mode==Thinking.Collapse)estimate.Input.AsSpan(context).Clear();
            if(mode==Thinking.CutLong)estimate.Input.AsSpan(context+2*n).Clear();
            values[b]=estimate.Think()[0];
        }
        return mode==Thinking.Unfiltered?0:evaluator.Margin;
    }
}
