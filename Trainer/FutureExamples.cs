using System;
using System.Linq;
using System.Threading.Tasks;

namespace Sandbrain;

/// <summary>Groups of equally likely alternative commands from a frozen actor.
/// Context is shared. Each target is an average of bootstrapped estimates at
/// several horizons, with exact rewards up to episode termination.</summary>
public sealed class FutureExamples
{
    public int Count { get; }
    public int Paths { get; }
    public int Width { get; }
    internal readonly int[] Groups;
    internal readonly int Common,Extra,Labels;
    internal readonly Half[] contexts,changes;
    internal readonly byte[] actions;
    internal readonly float[] targets;
    internal readonly int[] steps;
    internal readonly string Parent,WorldId;
    public int InputSize=>Common+Extra;
    public FutureExamples(int count,int paths,NeuralNet actor,Lookahead policy,int horizonCount)
    {
        policy.Validate(actor.Decides.Lengths);
        if(count<1 || paths<2 || paths>32 || horizonCount<1 ||
           policy.World.Encoder.Sees.Total!=actor.Plan.Mind.Length || policy.Evaluator!=null || policy.Rank!=null)
            throw new ArgumentException("Invalid branch archive dimensions or reader.");
        Parent=actor.Id;WorldId=policy.World.Dynamics.Id;
        Groups=actor.Decides.Lengths.ToArray();Count=count;Paths=paths;Width=policy.World.Width;
        Common=2*Width+Groups.Sum();Extra=Math.Max(4*Width,Groups.Sum());Labels=horizonCount;
        contexts=new Half[checked(Count*Common)];changes=new Half[checked(Count*Paths*4*Width)];
        actions=new byte[checked(Count*Paths*Groups.Length)];
        targets=new float[checked(Count*Paths*Labels)];steps=new int[Count];
    }
    public sealed class Work
    {
        readonly Thinker actor;
        readonly Imagining mind;
        readonly FutureExamples data;
        readonly float[] context;
        public Work(FutureExamples dataset,NeuralNet player,Lookahead policy,int seed)
        {
            data=dataset;
            if(player.Id!=data.Parent || policy.World.Dynamics.Id!=data.WorldId)
                throw new ArgumentException("Wrong actor or interaction model");
            actor=new Thinker(player);
            mind=new Imagining(policy with {Paths=dataset.Paths},dataset.Groups,seed);
            context=new float[data.Common];
        }
        public void Add(int row,ReadOnlySpan<Half> start,ReadOnlySpan<byte> controls,ReadOnlySpan<float> values)
        {
            if((uint)row>=data.Count || start.Length!=actor.Input.Length+actor.Remembered.Length ||
               controls.Length!=data.Paths*data.Groups.Length || values.Length!=data.Labels*data.Paths)
                throw new ArgumentException("Truncated group.");
            for(int k=0;k<start.Length;k++)
                if(!Half.IsFinite(start[k]))throw new ArithmeticException();
            for(int k=0;k<values.Length;k++)
                if(!float.IsFinite(values[k]))throw new ArithmeticException();
            for(int k=0;k<controls.Length;k++)
                if(controls[k]>=data.Groups[k%data.Groups.Length])throw new ArgumentException("Invalid control.");
            for(int i=0;i<actor.Input.Length;i++)actor.Input[i]=(float)start[i];
            for(int i=0;i<actor.Remembered.Length;i++)actor.Remembered[i]=(float)start[i+actor.Input.Length];
            var scores=actor.Think();
            mind.Examine(actor.OnItsMind,controls);
            FutureValue.Context(context,mind.Position,scores,data.Groups);
            for(int k=0;k<context.Length;k++)data.contexts[row*context.Length+k]=(Half)context[k];
            var trajectory=mind.Forecasts;
            for(int k=0;k<trajectory.Length;k++)data.changes[row*trajectory.Length+k]=(Half)trajectory[k];
            controls.CopyTo(data.actions.AsSpan(row*controls.Length));
            values.CopyTo(data.targets.AsSpan(row*values.Length));
            data.steps[row]=mind.Considered;
        }
    }
    internal void Context(Span<float> input,int row)
    {
        for(int j=0;j<Common;j++)input[j]=(float)contexts[row*Common+j];
    }
    internal void Example(Span<float> target,int row,int path,Evidence kind)
    {
        int branch=row*Paths+path,scan=4*Width;
        if(kind==Evidence.Command)
        {
            Simulation.DescribeMove(target,Groups,actions.AsSpan(branch*Groups.Length,Groups.Length));
            return;
        }
        int active=kind==Evidence.Immediate?scan/2:scan;
        for(int j=0;j<active;j++)target[j]=(float)changes[branch*scan+j];
        target[active..].Clear();
    }
}
