using System;
using System.Linq;
using System.Threading.Tasks;

namespace Sandbrain;

public static partial class DiscoveryFit
{
    sealed record Trace(float[] States,float[] Score,int Result);
    public sealed record LengthScore(int Depth,double SquaredError,double FractionStopping);
    public sealed record StoppingFit(Lookahead Policy,double Skip,double ExpectedDepth,double OutcomeError,
        double ConstantError,LengthScore[] ByLength,int ScoreGames,int StopGames,int HeldGames);
    static Trace[] Samples(InteractionModel model,int[] sizes,PairedGame[] games,int steps,int each,int seed)
    {
        int span=2*model.Width+1;
        var traces=new Trace[games.Length*each];
        Parallel.For(0,games.Length,new ParallelOptions{MaxDegreeOfParallelism=3},i=>{
            var rng=new Random(unchecked(seed+i*77891));
            var sim=new Simulation(model,sizes);var g=games[i];
            for(int r=0;r<each;r++)
            {
                int t=rng.Next(g.Turns-1);
                var trace=new Trace(new float[span*(steps+1)],new float[steps+1],g.Result);
                sim.Infer(g.At(t,model.Width)[..model.Width]);
                for(int d=0;d<=steps;d++)
                {
                    Lookahead.Fill(trace.States.AsSpan(d*span,span),sim.State,d,steps);
                    if(d==steps)break;
                    // Only the first observed move is given. Neither a real future
                    // command nor the other player's actual state enters a rollout.
                    if(d==0)g.Act(t,0,sizes.Length).CopyTo(sim.Ours);
                    else Scores.Choose(sim.Propose(default,out _),sizes,sim.Ours,1,rng);
                    sim.Advance(rng);
                }
                traces[i*each+r]=trace;
            }
        });
        return traces;
    }

    // Risk of an optional computation. Differentiate the expected loss of
    // stopping versus continuing, including the cost of all subsequent steps.
    // The auxiliary entropy term prevents a deterministic boundary at initialization.
    internal static float StopDerivative(ReadOnlySpan<float> values,ReadOnlySpan<float> logits,
        float result,float price,float entropy,Span<float> gradient)
    {
        if(logits.Length+1!=values.Length || gradient.Length!=logits.Length)throw new ArgumentException();
        static float Sq(float x)=>x*x;
        float later=Sq(values[^1]-result);
        for(int k=logits.Length-1;k>=0;k--)
        {
            float logit=logits[k],p=Lookahead.Probability(logit);
            float now=Sq(values[k]-result),advantage=price+later-now;
            gradient[k]=p*(1-p)*(advantage+entropy*logit);
            float h=p*MathF.Log(Math.Max(p,1e-9f))+(1-p)*MathF.Log(Math.Max(1-p,1e-9f));
            later=now+p*advantage+entropy*h;
        }
        float reached=1;
        for(int k=0;k<logits.Length;k++)
        {
            gradient[k]*=reached;reached*=Lookahead.Probability(logits[k]);
        }
        return later;
    }

    public static StoppingFit LearnStopping(InteractionModel model,int[] groups,PairedGame[] train,
        PairedGame[] held,int seed,int limit=24,int paths=4,int perGame=96,int steps=2200,
        float price=.0006f,float entropy=.012f)
    {
        model.Validate(groups);
        var games=train.Where(g=>!g.Exploratory).ToArray();
        if(limit is <1 or >128 || paths is <2 or >32 || games.Length<4 || perGame<1 || held.Length<1 || steps<1 ||
           !float.IsFinite(price+entropy) || price<0 || entropy<0 || held.Any(g=>g.Exploratory))
            throw new ArgumentException("Expected separate regular games and nonnegative cost.");
        foreach(var g in games.Concat(held))g.Check(model.Width,groups);
        var rng=new Random(seed);rng.Shuffle(games);
        int split=games.Length*3/4,span=2*model.Width+1;
        var examples=Samples(model,groups,games[..split],limit,perGame,rng.Next());
        var value=FitRows(rng,[span,48,1],steps,examples.Length,(i,x,y)=>{
            var item=examples[i];
            int d=rng.Next(limit+1);
            item.States.AsSpan(d*span,span).CopyTo(x);y[0]=item.Result;
        },.0016f);
        var calibration=Samples(model,groups,games[split..],limit,perGame,rng.Next());
        var testing=Samples(model,groups,held,limit,perGame,rng.Next());
        const int group=32;
        var gate=new BatchLearner(new NeuralNet([span*2+2,32,1],rng.Next()),limit*group);
        var judge=new Thinker(value);
        foreach(var tr in calibration.Concat(testing))
            for(int d=0;d<=limit;d++)
            {
                tr.States.AsSpan(d*span,span).CopyTo(judge.Input);
                tr.Score[d]=Math.Clamp(judge.Think()[0],-1f,1f);
            }
        var sample=new Trace[group];
        void Ask(Trace tr,int i)
        {
            for(int d=0;d<limit;d++)
                Lookahead.Question(gate.Input.AsSpan((i*limit+d)*gate.Inputs,gate.Inputs),
                    tr.States.AsSpan(0,span),tr.States.AsSpan(d*span,span),tr.Score[0],tr.Score[d]);
        }
        var gradient=new float[limit];
        for(int epoch=0;epoch<steps;epoch++)
        {
            for(int i=0;i<group;i++)Ask(sample[i]=calibration[rng.Next(calibration.Length)],i);
            var logits=gate.Predict(limit*group);
            for(int i=0;i<group;i++)
            {
                var tr=sample[i];
                // Train all suffixes so a rarely reached depth can still learn its own exit.
                int start= (i%2==0)?0:rng.Next(limit);
                StopDerivative(tr.Score.AsSpan(start),logits.AsSpan(i*limit+start,limit-start),
                    tr.Result,price,entropy,gradient.AsSpan(start));
                for(int k=start;k<limit;k++)gate.OutputGradient[i*limit+k]=gradient[k]*limit;
            }
            gate.Update(.002f*(1-.9f*epoch/steps));
        }
        var policy=new Lookahead(model,value,gate.Snapshot(),limit,paths);policy.Validate(groups);
        var errors=new double[limit+1];var ended=new double[limit+1];
        double expected=0,loss=0,constant=0,mean=games[..split].Average(g=>(double)g.Result);
        foreach(var tr in testing)
        {
            Ask(tr,0);var p=gate.Predict(limit);
            double left=1;
            for(int d=0;d<=limit;d++)
            {
                double stop=d==limit?left:left*(1-Lookahead.Probability(p[d]));
                double error=Math.Pow(tr.Score[d]-tr.Result,2);
                errors[d]+=error;ended[d]+=stop;loss+=error*stop;expected+=d*stop;left-=stop;
            }
            constant+=Math.Pow(tr.Result-mean,2);
        }
        int count=testing.Length;
        return new(policy,ended[0]/count,expected/count,loss/count,constant/count,
            Enumerable.Range(0,limit+1).Select(d=>new LengthScore(d,errors[d]/count,ended[d]/count)).ToArray(),
            split,games.Length-split,held.Length);
    }
}
