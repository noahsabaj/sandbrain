using System;
using System.Linq;

namespace Sandbrain;

/// <summary>Weights and inference budgets. A budget bounds computation, never
/// the number of environment commands the policy must execute.</summary>
public sealed record Lookahead(InteractionModel World,NeuralNet Value,NeuralNet Continue,int Limit,int Paths,NeuralNet Rank=null)
{
    public FutureValue Evaluator { get; init; }
    public Lookahead(InteractionModel world,NeuralNet value,NeuralNet continuation,int limit,int paths,
        NeuralNet rank,FutureValue evaluator) : this(world,value,continuation,limit,paths,rank)
        => Evaluator=evaluator;

    internal static float Fill(Span<float> x,ReadOnlySpan<float> state,int depth,int limit)
    {
        state.CopyTo(x);
        return x[state.Length]=(float)depth/limit;
    }
    internal static void Question(Span<float> x,ReadOnlySpan<float> root,ReadOnlySpan<float> now,float first,float value)
    {
        root.CopyTo(x);now.CopyTo(x[root.Length..]);x[^2]=first;x[^1]=value;
    }
    public void Validate(int[] groups)
    {
        World.Validate(groups);
        if(Evaluator!=null && Rank!=null)throw new ArgumentException("Use a single ranking method.");
        Evaluator?.Validate(World.Width,groups);
        if(Rank!=null && (Rank.Remembers!=0 || Rank.Middle!=null || Rank.Decides.Total!=1 ||
            Rank.Sees.Total!=3*World.Width+groups.Sum()+2))
            throw new ArgumentException("Expected a comparable branch score.");
        int width=2*World.Width+1;
        if(Limit is <1 or >128 || Paths is <2 or >32 ||
           Value.Sees.Total!=width || Continue.Sees.Total!=width*2+2 ||
           Value.Decides.Total!=1 || Continue.Decides.Total!=1 ||
           Value.Remembers!=0 || Continue.Remembers!=0 || Value.Middle!=null || Continue.Middle!=null)
            throw new ArgumentException("Expected scalar lookahead weights with valid budgets.");
    }
    internal static void Branch(Span<float> input,ReadOnlySpan<float> position,
        ReadOnlySpan<float> endpoint,int[] sizes,ReadOnlySpan<byte> command,float value,float progress)
    {
        int n=endpoint.Length;
        position.CopyTo(input);
        for(int k=0;k<n;k++)input[2*n+k]=endpoint[k]-position[k];
        Simulation.DescribeMove(input[(3*n)..^2],sizes,command);
        input[^2]=value;input[^1]=progress;
    }
    internal static float Probability(float x)=>Scores.Probability(x,24);
}
