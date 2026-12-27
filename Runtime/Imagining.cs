using System;

namespace Sandbrain;

/// <summary>Experimental interventions. Ordinary play uses Adaptive.</summary>
public enum Thinking { Adaptive, Off, Forget, Blind, ReverseValues, OneStep, Regular, Unlimited, NoForecast, SwapForecasts, Collapse, CutLong, Unfiltered }

/// <summary>A search workspace for one agent, recreated at match start. Actions are
/// proposed at the current position. All simulated moves are discarded after this turn.
/// Only the winning latent destination can be retained, subject to a learned test.</summary>
public sealed partial class Imagining
{
    readonly int[] groups;
    readonly int n,limit,paths,stride;
    readonly Simulation thought;
    readonly Predictor value,gate,rank;
    readonly Random random;
    readonly float[] root,intent,future,values,noise,proposal;
    readonly byte[] starts,reply;
    readonly Thinking mode;
    bool holding;
    int noiseRows;
    public bool HasIntent=>holding;
    public int Considered {get;private set;}
    public int Computed {get;private set;}
    public int Chosen {get;private set;}
    public bool Retained {get;private set;}
    public bool Changed {get;private set;}
    public float Go {get;private set;}
    public float Compatibility {get;private set;}
    public readonly int[] Lengths;
    public readonly byte[] Commands,Replies;
    public ReadOnlySpan<float> Destinations=>future;
    public ReadOnlySpan<float> Values=>values;
    public ReadOnlySpan<float> Intent=>holding?intent:default;
    public int ActiveLength {get;private set;}
    public int Distinct {get;private set;}
    public Imagining(Lookahead policy,int[] sizes,int seed,Thinking intervention=Thinking.Adaptive)
    {
        policy.Validate(sizes);
        groups=new int[sizes.Length];sizes.CopyTo(groups,0);n=policy.World.Width;limit=policy.Limit;paths=policy.Paths;
        thought=new Simulation(policy.World,sizes);value=new Predictor(policy.Value);gate=new Predictor(policy.Continue);
        mode=intervention;random=new Random(seed);
        evaluator=policy.Evaluator;
        if(evaluator!=null)estimate=new Thinker(evaluator.Scorer);
        if(evaluator==null && mode is Thinking.SwapForecasts or Thinking.Collapse or Thinking.CutLong or Thinking.Unfiltered)
            throw new ArgumentException("Expected a future evaluator for this test.");
        if(policy.Rank!=null)rank=new Predictor(policy.Rank);
        if(mode==Thinking.NoForecast && rank==null)throw new ArgumentException("No paired ranker.");
        root=new float[2*n+1];intent=new float[n];future=new float[paths*n];values=new float[paths];
        stride=2*groups.Length+1;
        noise=new float[stride*limit];proposal=new float[policy.World.Proposal.Decides.Total-1];
        if(evaluator!=null)RecordForecasts();
        reply=new byte[groups.Length];starts=new byte[paths*groups.Length];Lengths=new int[paths];
        Commands=new byte[limit*starts.Length];Replies=new byte[Commands.Length];
    }
    // Exogenous draws are coupled across futures. A choice changes the future via
    // the learned distributions, rather than by giving it a different random opponent.
    void Draw(ReadOnlySpan<float> distribution,Span<byte> selected,int offset)
    {
        int k=0;
        for(int g=0;g<groups.Length;g++)
        {
            selected[g]=(byte)Scores.Sample(distribution.Slice(k,groups[g]),noise[offset+g]);
            k+=groups[g];
        }
    }
    float Evaluate(int d)
    {
        Lookahead.Fill(value.Input,thought.State,d,limit);
        return Math.Clamp(value.Think()[0],-1f,1f);
    }
    float More(float prior,float estimate)
    {
        Lookahead.Question(gate.Input,root,value.Input,prior,estimate);
        return Lookahead.Probability(gate.Think()[0]);
    }
    public void Reset()
    {
        holding=false;ActiveLength=0;
    }
    public void Decide(ReadOnlySpan<float> features,ReadOnlySpan<float> scores,Span<byte> chosen)
    {
        if(scores.Length!=proposal.Length || chosen.Length!=groups.Length)
            throw new ArgumentException("The policy and controls are incompatible.");
        Considered=0;Computed=0;Chosen=-1;Retained=false;Changed=false;Distinct=0;Go=Compatibility=0;
        Array.Clear(Lengths);
        if(mode==Thinking.Off)return;
        thought.Observe(features);
        if(mode==Thinking.Blind)thought.State.AsSpan(n).Clear();
        float prior=Evaluate(0);
        value.Input.CopyTo(root,0);
        Go=More(prior,prior);
        // The old target is compared to the current situation before new simulation.
        ReadOnlySpan<float> proposed=default;
        if(holding)
        {
            proposed=thought.Propose(intent,out float p);Compatibility=p;
            holding=Retained=random.NextSingle()<p;
            if(holding)ActiveLength++;
            else ActiveLength=0;
        }
        if(mode is not (Thinking.Unlimited or Thinking.Regular) && random.NextSingle()>=Go)return;
        if(!holding)proposed=thought.Propose(default,out _);
        // A product of the original action prior and the learned conditional proposal.
        // The latter was trained on the actor's own moves and achieved destinations.
        for(int j=0;j<scores.Length;j++)proposal[j]=.8f*scores[j]+.2f*proposed[j];
        chosen.CopyTo(starts);
        int count=groups.Length;
        for(int b=1;b<paths;b++)
        {
            int col=0;
            for(int g=0;g<count;g++)
            {
                starts[b*count+g]=(byte)Scores.Sample(proposal.AsSpan(col,groups[g]),random.NextSingle());
                col+=groups[g];
            }
        }
        PrepareAlternatives(starts,proposal);
        Roll(prior);
        Select(scores,chosen);
    }
    // No calls are emitted unless a host supplies the optional intervention.
    partial void PrepareAlternatives(Span<byte> commands,ReadOnlySpan<float> distribution);
    // Offline valuation uses exactly the same simulator, but can provide the
    // candidate controls actually executed in a matched training experiment.
    public void Examine(ReadOnlySpan<float> features,ReadOnlySpan<byte> moves)
    {
        if(moves.Length!=starts.Length)throw new ArgumentException("Expected one action per trajectory.");
        Reset();Considered=Computed=Distinct=0;Chosen=-1;Retained=Changed=false;Go=Compatibility=0;
        thought.Observe(features);
        float prior=Evaluate(0);value.Input.CopyTo(root,0);
        moves.CopyTo(starts);
        RecordForecasts();
        Roll(prior);
    }
    float[] forecast;
    /// <summary>Enable diagnostic traces before play. Ordinary policies need no trace buffer.</summary>
    public void RecordForecasts()=>forecast??=new float[paths*4*n];
    public ReadOnlySpan<float> Forecasts=>Considered==0?default:forecast;
    public ReadOnlySpan<float> Position=>root.AsSpan(0,2*n);
    void Roll(float prior)
    {
        int count=groups.Length;
        noiseRows=0;
        if(forecast!=null)Array.Clear(forecast);
        for(int b=0;b<paths;b++)
        {
            root.AsSpan(0,2*n).CopyTo(thought.State);
            var first=starts.AsSpan(b*count,count);
            int previous=0;
            while(previous<b && !first.SequenceEqual(starts.AsSpan(previous*count,count)))previous++;
            if(previous<b)
            {
                // The simulated draws, start, goal and first command are identical.
                // Preserve the sampled multiplicity and tie order, reusing the whole path.
                Lengths[b]=Lengths[previous];values[b]=values[previous];
                Considered+=Lengths[b];
                Array.Copy(future,previous*n,future,b*n,n);
                if(forecast!=null)Array.Copy(forecast,previous*4*n,forecast,b*4*n,4*n);
                int from=previous*count*limit,to=b*count*limit,used=Lengths[b]*count;
                Array.Copy(Commands,from,Commands,to,used);
                Array.Copy(Replies,from,Replies,to,used);
                continue;
            }
            Distinct++;
            for(int d=0;d<limit;d++)
            {
                int at=d*stride;
                if(d>=noiseRows)
                {
                    for(int j=0;j<stride;j++)noise[at+j]=random.NextSingle();
                    noiseRows++;
                }
                if(d==0) first.CopyTo(thought.Ours);
                else Draw(thought.Propose(Intent,out _),thought.Ours,at);
                // Simultaneous play means the first opponent distribution and
                // draw are common to every candidate.
                if(d==0)
                {
                    if(b==0)Draw(thought.Respond(),reply,count);
                    reply.CopyTo(thought.Theirs,0);
                }
                else Draw(thought.Respond(),thought.Theirs,at+count);
                int slot=(b*limit+d)*count;
                thought.Ours.CopyTo(Commands,slot);thought.Theirs.CopyTo(Replies,slot);
                thought.Step(thought.Ours,thought.Theirs);
                if(mode==Thinking.Blind)thought.State.AsSpan(n).Clear();
                // Save a first-step and time-averaged change for both latent views.
                int feature=b*4*n;
                if(forecast!=null)for(int j=0;j<2*n;j++)
                {
                    float delta=thought.State[j]-root[j];
                    if(d==0)forecast[feature+j]=delta;
                    forecast[feature+2*n+j]+=delta;
                }
                float score=Evaluate(d+1);
                Considered++;Computed++;Lengths[b]=d+1;
                bool stop=d+1==limit || mode==Thinking.OneStep ||
                    (mode==Thinking.Regular ? d+1==8 : mode!=Thinking.Unlimited && noise[at+stride-1]>=More(prior,score));
                if(!stop)continue;
                if(forecast!=null)for(int j=0;j<2*n;j++)forecast[feature+2*n+j]/=d+1;
                if(rank!=null)
                {
                    Lookahead.Branch(rank.Input,root.AsSpan(0,2*n),thought.State.AsSpan(0,n),groups,
                        first,score,(float)(d+1)/limit);
                    if(mode==Thinking.NoForecast)
                    {
                        rank.Input.AsSpan(n,2*n).Clear();
                        rank.Input.AsSpan(rank.Input.Length-2).Clear();
                    }
                    score=rank.Think()[0];
                }
                values[b]=score;
                thought.State.AsSpan(0,n).CopyTo(future.AsSpan(b*n,n));
                break;
            }
        }
    }
    void Select(ReadOnlySpan<float> scores,Span<byte> chosen)
    {
        int count=groups.Length;
        float margin=estimate==null?0:ScoreFutures(scores);
        int best=FutureValue.Decide(values,margin);
        Chosen=mode==Thinking.ReverseValues?(best+1)%paths:best;
        var decision=starts.AsSpan(Chosen*count,count);
        Changed=!decision.SequenceEqual(chosen);
        decision.CopyTo(chosen);
        if(!holding && mode!=Thinking.Forget)
        {
            future.AsSpan(Chosen*n,n).CopyTo(intent);
            holding=true;ActiveLength=1;
        }
    }
}
