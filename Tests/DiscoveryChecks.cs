using System;
using System.Linq;
using Sandbrain;
using static Test;

static class DiscoveryChecks
{
    public static void Run(Action<string,bool,string> check)
    {
        var data=new Random(1230);
        // Check derivatives for a single row and for a nonconstant continuation
        // at the beginning, middle and end of a sequence.
        double maximum=0;
        foreach(int size in new[]{1,7,31})
        {
            const int n=5;
            var x=Signed(data,2*n*size);var f=new float[x.Length/2];var adjoint=Signed(data,n);
            float Loss(){DiscoveryFit.Summarize(x,f,n);return Rows.Dot(f.AsSpan(0,n),adjoint);}
            Loss();
            var actual=new float[x.Length];
            DiscoveryFit.QuestionDerivative(x,f,actual,adjoint.ToArray());
            for(int i=0;i<x.Length;i++)
            {
                maximum=Math.Max(maximum,Math.Abs(Slope(x,i,.002f,()=>Loss())-actual[i]));
            }
        }
        check("learned questions differentiate both the signal and the stopping probability",maximum<.00015,$"maximum derivative error {maximum:G4}");

        int[] heads=[3,2,4];
        var policy=new NeuralNet(Discovery.Recurrent(12,32,16,16,heads.Sum()),data)
            .Taught([("senses",12)],[("a",3),("b",2),("c",4)]);
        var actions=new[]{new byte[]{0,0,1,2,1,2,1,0,3},new byte[]{1,1,2,1,0,0,2,1,3},new byte[]{2,1,3,0,0,1,1,1,0}};
        int width=policy.Plan.Mind.Length;
        var encoder=new NeuralNet([width,16],39);
        var delta=new NeuralNet([25,32,16],40);
        var value=new NeuralNet([16,16,1],41);
        var response=new NeuralNet([width,32,7],42);
        var b=Discovery.Predictive(policy,response);
        var c=Discovery.Imagine(policy,encoder,delta,value,actions,3);
        var source=new Thinker(policy);var imagine=new Thinker(NeuralNet.Load(c.Save(new Label(),true)));
        var answer=new Thinker(b);var expect=new Thinker(response);
        var code=new Thinker(encoder);var shift=new Thinker(delta);var assess=new Thinker(value);
        double difference=0,drift=0,forecast=0;
        // Both checks below simulate by hand. They share only how a command is written and how a step is added
        void OneHot(Span<float> into,ReadOnlySpan<byte> command)
        {
            for(int j=0,k=0;j<command.Length;k+=heads[j%heads.Length],j++)into[k+command[j]]=1;
        }
        void Advance(float[] state,ReadOnlySpan<float> command)
        {
            state.CopyTo(shift.Input,0);command.CopyTo(shift.Input.AsSpan(state.Length));
            var residual=shift.Think();
            for(int i=0;i<state.Length;i++)state[i]+=residual[i];
        }
        for(int step=0;step<128;step++)
        {
            for(int k=0;k<source.Input.Length;k++)source.Input[k]=Signed(data);
            source.Input.CopyTo(imagine.Input,0);source.Input.CopyTo(answer.Input,0);
            source.Think();imagine.Think();answer.Think();
            foreach(var trained in new[]{imagine,answer})
            {
                difference=Math.Max(difference,Apart(source.Output,trained.Output));
                drift=Math.Max(drift,Apart(source.Remembered,trained.Remembered));
            }
            source.OnItsMind.CopyTo(code.Input);source.OnItsMind.CopyTo(expect.Input);
            forecast=Math.Max(forecast,Apart(expect.Think(),answer.OnItsMind[width..]));
            var start=code.Think().Select(MathF.Tanh).ToArray();
            for(int path=0;path<actions.Length;path++)
            {
                var now=start.ToArray();
                for(int t=0;t<3;t++)
                {
                    var command=new float[9];
                    OneHot(command,actions[path].AsSpan(t*heads.Length,heads.Length));
                    Advance(now,command);
                }
                now.CopyTo(assess.Input,0);
                var y=now.Zip(start,(x,old)=>x-old).Append(assess.Think()[0]).ToArray();
                forecast=Math.Max(forecast,Apart(y,imagine.OnItsMind.Slice(width+path*17,17)));
            }
        }
        check("attaching prediction and imagination leaves the untrained decision and state intact",difference<1e-6 && drift<1e-6,$"output {difference}, memory {drift}");
        check("compiled imagination matches explicit action-conditioned simulation",forecast<1e-5,$"128 starts, 3 candidates of 3 actions, maximum discrepancy {forecast:G4}");
        // This tests the shared, differentiable training unroll separately from
        // the command-folded runtime graph. A zero dynamics target is known exactly.
        var training=DiscoveryFit.Unroll(delta,3,3);
        for(int t=0;t<actions.Length;t++)
        {
            OneHot(training.Input.AsSpan(t*training.Inputs+16),actions[t]);
        }
        var measured=training.Predict(3);
        double mismatch=0;
        for(int path=0;path<3;path++)
        {
            var state=new float[16];
            for(int t=0;t<3;t++)
            {
                Advance(state,training.Input.AsSpan(path*training.Inputs+16+t*9,9));
                mismatch=Math.Max(mismatch,Apart(state,measured.AsSpan((path*3+t)*16,16)));
            }
        }
        var stationary=new DiscoveryFit.Experiment(new float[16],[new float[48],new float[48],new float[48]]);
        var fixedModel=DiscoveryFit.Calibrate(delta,heads,actions,[stationary,stationary],100,82);
        var after=DiscoveryFit.Unroll(fixedModel,3,3);
        training.Input.CopyTo(after.Input,0);
        static double Energy(float[] x)=>x.Sum(t=>(double)t*t);
        var ratio=Energy(after.Predict(3))/Energy(measured);
        check("paired alternatives train one shared transition through time",mismatch<1e-5 && ratio<.35,
            $"maximum discrepancy {mismatch:g3}, retained error {ratio:p2}");
        bool fails=false;
        try{ Discovery.Imagine(policy,encoder,delta,value,[actions[0],new byte[]{4,0,1}],1); }
        catch(ArgumentException){fails=true;}
        check("invalid imagined controls are rejected",fails,"outside the three-way first control");
    }
}
