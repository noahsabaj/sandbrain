using System;
using System.Linq;

namespace Sandbrain;

/// <summary>A conditional simulator for a simultaneous two-player game. Each player
/// uses its own instance of Simulation. Only the shared weights may be reused.</summary>
public sealed record InteractionModel(NeuralNet Encoder, NeuralNet Belief, NeuralNet Proposal,
    NeuralNet Response, NeuralNet Dynamics)
{
    public int Width => Encoder.Decides.Total;
    public void Validate(int[] groups)
    {
        int n=Width,a=groups.Sum();
        void Dense(NeuralNet m,int input,int output)
        {
            if(m.Remembers!=0 || m.Middle!=null || m.Sees.Total!=input || m.Decides.Total!=output)
                throw new ArgumentException("Incompatible stateless interaction module.");
        }
        if(n<=0 || groups.Length<1 || groups.Any(k=>k<=0 || k>256))
            throw new ArgumentException("Expected nonempty groups of categorical actions.");
        Dense(Encoder,Encoder.Sees.Total,n);
        Dense(Belief,n,n);
        Dense(Proposal,3*n+1,a+1);
        Dense(Response,2*n,a);
        Dense(Dynamics,2*(n+a),2*n);
    }
}

public sealed class Simulation
{
    readonly Thinker encoder;
    readonly Predictor belief,changes,response,proposal;
    readonly int[] indices;
    readonly int[] sizes;
    readonly int n,actions;
    public readonly float[] State;
    public readonly byte[] Ours,Theirs;

    public Simulation(InteractionModel model,int[] groups)
    {
        model.Validate(groups);sizes=groups.ToArray();actions=sizes.Sum();n=model.Width;
        indices=new int[groups.Length*2];
        State=new float[2*n];Ours=new byte[sizes.Length];Theirs=new byte[sizes.Length];
        encoder=new(model.Encoder);belief=new(model.Belief);changes=new(model.Dynamics);
        response=new(model.Response);proposal=new(model.Proposal);
    }

    internal static void Code(Thinker encoder,ReadOnlySpan<float> features,Span<float> result)
    {
        if(features.Length!=encoder.Input.Length || result.Length!=encoder.Output.Length)
            throw new ArgumentException("Encoding width mismatch.");
        features.CopyTo(encoder.Input);
        var z=encoder.Think();
        for(int j=0;j<z.Length;j++) result[j]=MathF.Tanh(z[j]);
    }

    public void Observe(ReadOnlySpan<float> features)
    {
        Code(encoder,features,State.AsSpan(0,n));
        Infer(State.AsSpan(0,n));
    }
    public void Infer(ReadOnlySpan<float> own)
    {
        if(own.Length!=n)throw new ArgumentException("Expected one local code.");
        own.CopyTo(belief.Input);own.CopyTo(State);
        var guess=belief.Think();
        for(int k=0;k<n;k++)State[n+k]=Math.Clamp(guess[k],-1f,1f);
    }
    internal static void Condition(Span<float> input,ReadOnlySpan<float> pair,ReadOnlySpan<float> goal)
    {
        pair.CopyTo(input);var part=input.Slice(pair.Length,pair.Length/2);
        if(goal.IsEmpty)part.Clear();
        else for(int k=0;k<part.Length;k++)part[k]=goal[k]-pair[k];
        input[^1]=goal.IsEmpty?0:1;
    }
    public ReadOnlySpan<float> Propose(ReadOnlySpan<float> goal,out float compatible)
    {
        if(!goal.IsEmpty && goal.Length!=n)throw new ArgumentException("Invalid intent.");
        Condition(proposal.Input,State,goal);
        var scores=proposal.Think();
        compatible=Scores.Probability(scores[^1]);
        return scores.AsSpan(0,actions);
    }
    public ReadOnlySpan<float> Respond()
    {
        State.CopyTo(response.Input,0);return response.Think();
    }
    public void Step(ReadOnlySpan<byte> ours,ReadOnlySpan<byte> theirs)
    {
        if(ours.Length!=sizes.Length || theirs.Length!=sizes.Length)
            throw new ArgumentException("Expected a simultaneous move.");
        int col=2*n;
        for(int j=0;j<sizes.Length;j++)
        {
            if(ours[j]>=sizes[j] || theirs[j]>=sizes[j])throw new ArgumentException("Invalid action choice.");
            indices[j]=col+ours[j];
            indices[sizes.Length+j]=col+actions+theirs[j];
            col+=sizes[j];
        }
        var delta=changes.Step(State,indices);
        for(int j=0;j<State.Length;j++)State[j]=Math.Clamp(State[j]+delta[j],-1f,1f);
    }
    public void Advance(Random random,bool neutral=false)
    {
        if(neutral)State.AsSpan(n).Clear();
        var distribution=Respond();
        Scores.Choose(distribution,sizes,Theirs,1f,random);
        Step(Ours,Theirs);
        if(neutral)State.AsSpan(n).Clear();
    }

    internal static void DescribeMove(Span<float> row,int[] sizes,ReadOnlySpan<byte> choices)
    {
        row.Clear();int at=0;
        for(int g=0;g<sizes.Length;g++)
        {
            if(choices[g]>=sizes[g])throw new ArgumentException("Invalid action choice.");
            row[at+choices[g]]=1;at+=sizes[g];
        }
    }
}
