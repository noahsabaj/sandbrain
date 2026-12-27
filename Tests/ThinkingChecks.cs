using System;
using System.Linq;
using Sandbrain;

static class ThinkingChecks
{
    internal static void Run(Action<string,bool,string> check)
    {
        float[] scores=[-.3f,.5f,.1f,-.3f,.7f];
        float[] logits=[.8f,.1f,-1.8f,.4f];
        var target=new float[logits.Length];
        float Metric(float[] into)=>DiscoveryFit.StopDerivative(scores,logits,.5f,.02f,.01f,into);
        Metric(target);var scratch=new float[logits.Length];
        double worst=0;
        for(int i=0;i<logits.Length;i++)
        {
            float old=logits[i],h=.002f;
            logits[i]=old+h;float high=Metric(scratch);logits[i]=old-h;float low=Metric(scratch);
            logits[i]=old;worst=Math.Max(worst,Math.Abs((high-low)/(2*h)-target[i]));
        }
        check("optimal stopping includes the cost and the chance of reaching each later decision",worst<.0001,$"worst error {worst:g3}");

        const int n=4,a=5;
        int[] sizes=[2,3];
        var model=new InteractionModel(new NeuralNet([6,n],1),new NeuralNet([n,n],2),
            new NeuralNet([3*n+1,a+1],3),new NeuralNet([2*n,a],4),new NeuralNet([2*(n+a),8,2*n],5));
        NeuralNet Fixed(float bias)
        {
            var weights=new float[4*n+5];weights[^1]=bias;return new NeuralNet([4*n+4,1],weights);
        }
        var p=new Lookahead(model,new NeuralNet([2*n+1,1],6),Fixed(50),7,4);
        var off=new Imagining(p,sizes,1,Thinking.Off);
        var soon=new Imagining(p with {Continue=Fixed(-50)},sizes,1);
        var late=new Imagining(p,sizes,1);var same=new Imagining(p,sizes,1);
        byte[] cmd=[0,2],other=[0,2];float[] own=[.4f,-.8f,0,.4f,.7f,.9f];
        float[] prior=[.2f,.1f,.5f,0,.4f];
        off.Decide(own,prior,cmd);soon.Decide(own,prior,cmd);
        check("skipping simulation keeps the original joint command",soon.Considered==0 && cmd.SequenceEqual(other) && !soon.HasIntent,"no action override");
        bool match=true,legal=true;
        for(int k=0;k<64;k++)
        {
            own[2]=k*.03f;late.Decide(own,prior,cmd);same.Decide(own,prior,other);
            match&=cmd.SequenceEqual(other)&&late.Intent.SequenceEqual(same.Intent)&&late.Values.SequenceEqual(same.Values);
            legal&=late.Lengths.All(x=>x==7) && late.Considered==28;
            for(int j=0;j<late.Commands.Length;j++)legal&=late.Commands[j]<sizes[j%2]&&late.Replies[j]<sizes[j%2];
        }
        check("the same seed replays every candidate, decision and destination",match&&legal,"64 decisions, four paths, two simultaneous players");
        var deterministic=new Imagining(p,sizes,75);
        byte[] certain=[0,1];
        float[] narrow=[100,-100,-100,100,-100];
        deterministic.Decide(own,narrow,certain);
        check("duplicate proposals reuse equal futures while preserving their original order",
            deterministic.Considered==28 && deterministic.Computed==7 && deterministic.Distinct==1 &&
            deterministic.Chosen==0 && deterministic.Values.ToArray().Distinct().Count()==1,
            $"computed {deterministic.Computed} of {deterministic.Considered}");
        late.Reset();
        check("a fresh match clears the latent destination",late.ActiveLength==0&&!late.HasIntent,"no previous plan");
        var goals=new float[3*n+1];var pair=new float[2*n];
        Simulation.Condition(goals,pair,own.AsSpan(0,n));Simulation.Condition(goals,pair,default);
        check("an absent goal cannot leak a previous target",goals.All(x=>x==0),"input cleared");
        bool rejected=false;
        try{model.Validate([2,2]);}catch(ArgumentException){rejected=true;}
        check("misaligned interaction modules fail before the game begins",rejected,"wrong action width");
        var examples=Enumerable.Range(0,64).Select(i=>Enumerable.Range(0,p.Paths).Select(j=>
            new DiscoveryFit.Alternative(new float[8],new float[4],[(byte)(j%2),0],1,0f,(j%2)*2-1)).ToArray()).ToArray();
        var r=DiscoveryFit.LearnRanking(p,sizes,examples[..48],examples[48..],1,200);
        check("paired terminal outcomes can teach a relative preference",r.HeldMse<r.NullMse*.05,
            $"error {r.HeldMse:g3}, tied predictions {r.NullMse:g3}");
    }
}
