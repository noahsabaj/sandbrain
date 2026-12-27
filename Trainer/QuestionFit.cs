using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>Discover discounted questions from unlabeled experience. Answering a
/// question about another trajectory must predict its match outcome. Only
/// the response network is needed at play time.</summary>
public static partial class DiscoveryFit
{
    public sealed record Question( NeuralNet Generator, NeuralNet Answers, NeuralNet Evaluator,
        double[] MeanHorizon, double[] Variation, double PredictMse, double ConstantMse,
        double OutcomeMse, double NullMse, double TimingChange, double SignalChange );

    static float Carry( float x ) => 1f/(1f+MathF.Exp(-x));
    // Backward temporal scan, closed at the end of the *current* trajectory.
    // At the last observation the stopping probability is one.
    internal static void Summarize( ReadOnlySpan<float> activations, Span<float> targets, int channels )
    {
        if (channels<1 || targets.Length%channels!=0 || activations.Length!=2*targets.Length)
            throw new ArgumentException("Use a signal and a continuation logit per channel.");
        for(int at=targets.Length-channels;at>=0;at-=channels)
            for(int k=0;k<channels;k++)
            {
                float x=MathF.Tanh(activations[2*at+k]);
                if(at+channels==targets.Length)targets[at+k]=x;
                else targets[at+k]=x+Carry(activations[2*at+channels+k])*(targets[at+channels+k]-x);
            }
    }

    internal static void QuestionDerivative( ReadOnlySpan<float> activations, ReadOnlySpan<float> targets,
        Span<float> gradient, Span<float> direction )
    {
        int width=direction.Length;
        if(width==0 || targets.Length%width!=0 || activations.Length!=2*targets.Length || gradient.Length!=activations.Length)
            throw new ArgumentException("Inconsistent question derivatives.");
        for(int at=0;at<targets.Length;at+=width)
            for(int k=0;k<width;k++)
            {
                float c=MathF.Tanh(activations[2*at+k]);
                bool last=at+width==targets.Length;
                float g=last ? 0 : Carry(activations[2*at+width+k]);
                gradient[2*at+k]=direction[k]*(1-g)*(1-c*c);
                gradient[2*at+width+k]=last ? 0 : direction[k]*g*(1-g)*(targets[at+width+k]-c);
                direction[k]*=g;
            }
    }

    // A non-parametric inner learner regresses answers on recurrent features
    // of other games. Backpropagate the held-out outcome loss through these
    // estimates, including every earlier signal and stopping probability.
    static (NeuralNet Generator, NeuralNet Evaluator, double Signal, double Timing) Discover(
        Random rng, ExperienceStream[] fit,int width,int inputs,int n,int steps )
    {
        const int samples=24, span=96;
        var initial=new NeuralNet([inputs,2*n],rng.Next()).GetParameters();
        // All questions start with the same bias, without a clock or fixed assignment.
        initial.AsSpan(initial.Length-n).Fill(2f);
        var questions=new BatchLearner(new NeuralNet([inputs,2*n],initial),samples*span);
        var value=new BatchLearner(new NeuralNet([n,1],rng.Next()),samples);
        var q=new float[samples*span*n];var grad=new float[samples*n];
        var pool=Enumerable.Range(0,fit.Length).ToArray();
        var starts=new int[samples+1];var data=new float[samples*width];
        var kernels=new float[samples*samples];
        int rows=Math.Min(fit.Length,samples);
        (int At,int Size) Window(int j) => (starts[j]*n,(starts[j+1]-starts[j])*n);
        for(int step=0;step<steps;step++)
        {
            int length=0;
            for(int j=0;j<rows;j++)
            {
                int pick=rng.Next(j,pool.Length);
                (pool[j],pool[pick])=(pool[pick],pool[j]);
                var game=fit[pool[j]];
                int t=rng.Next(game.Steps-1);
                int count=Math.Min(game.Steps-1-t,span);
                var state=data.AsSpan(j*width,width);
                game.Features.AsSpan(t*width,width).CopyTo(state);
                float norm=MathF.Sqrt(Rows.Dot(state,state)+1e-6f);
                for(int k=0;k<width;k++) state[k]/=norm;
                // Only later observations are labels. Game IDs and rival labels
                // never enter the network or the similarity calculation.
                game.Public.AsSpan((t+1)*inputs,count*inputs).CopyTo(questions.Input.AsSpan(length*inputs));
                starts[j]=length;length+=count;
            }
            starts[rows]=length;
            var raw=questions.Predict(length);
            for(int j=0;j<rows;j++)
            {
                var (at,size)=Window(j);
                Summarize(raw.AsSpan(2*at,2*size),q.AsSpan(at,size),n);
            }
            Array.Clear(value.Input);
            for(int i=0;i<rows;i++)
            {
                float sum=0;
                for(int j=0;j<rows;j++)
                {
                    float mass=i==j?0:MathF.Exp(9f*(Rows.Dot(data.AsSpan(i*width,width),data.AsSpan(j*width,width))-1f));
                    sum+=mass;kernels[i*rows+j]=mass;
                }
                for(int j=0;j<rows;j++)
                {
                    float v=kernels[i*rows+j]/=sum;
                    for(int k=0;k<n;k++)value.Input[i*n+k]+=v*q[starts[j]*n+k];
                }
            }
            var predicted=value.Predict(rows);
            Array.Clear(grad);
            for(int i=0;i<rows;i++)
            {
                float error=predicted[i]-fit[pool[i]].Result;
                value.OutputGradient[i]=error;
                for(int j=0;j<rows;j++)
                {
                    float v=error*kernels[i*rows+j]*length/rows;
                    for(int k=0;k<n;k++)grad[j*n+k]+=v*value.Net.Parameters[k];
                }
            }
            for(int j=0;j<rows;j++)
            {
                var (at,size)=Window(j);
                QuestionDerivative(raw.AsSpan(2*at,2*size),q.AsSpan(at,size),questions.OutputGradient.AsSpan(2*at,2*size),grad.AsSpan(j*n,n));
            }
            float rate=.003f*(1f-.75f*step/steps);
            questions.Update(rate);value.Update(rate);
        }
        var net=questions.Snapshot();
        var current=net.GetParameters();
        double Change(int off)
        {
            double total=0;
            for(int k=off;k<off+n;k++)
            {
                for(int j=0;j<inputs;j++)total+=Math.Pow(current[k*inputs+j]-initial[k*inputs+j],2);
                total+=Math.Pow(current[2*inputs*n+k]-initial[2*inputs*n+k],2);
            }
            return Math.Sqrt(total);
        }
        return (net,value.Snapshot(),Change(0),Change(n));
    }

    public static Question LearnQuestions( NeuralNet actor, ExperienceStream[] fit, ExperienceStream[] held,
        int seed,int channels=16,int steps=1200 )
    {
        if(channels<1 || fit.Length<2 || held.Length==0 || steps<1)throw new ArgumentException("Need separate complete matches.");
        int inputs=actor.Sees.Total,width=actor.Plan.Mind.Length,n=channels;
        foreach(var game in fit.Concat(held))game.Check(inputs,width,actor.Decides.Lengths);
        var rng=new Random(seed);
        var (teacher,judge,sig,clock)=Discover(rng,fit,width,inputs,n,steps);
        var sum=new double[n];var second=new double[n];int samples=0;
        float[] Targets(ExperienceStream game,bool inspect)
        {
            var thinker=new Thinker(teacher);
            var raw=new float[game.Steps*2*n];
            var targets=new float[game.Steps*n];
            for(int t=0;t<game.Steps;t++)
            {
                game.Public.AsSpan(t*inputs,inputs).CopyTo(thinker.Input);
                thinker.Think().CopyTo(raw,t*2*n);
                if(inspect)
                {
                    for(int k=0;k<n;k++)
                    {
                        double v=Carry(raw[t*2*n+n+k]);
                        sum[k]+=v;second[k]+=v*v;
                    }
                    samples++;
                }
            }
            Summarize(raw,targets,n);return targets;
        }
        var target=fit.Select(g=>Targets(g,false)).ToArray();
        var slots=Positions(fit,1);
        var mean=new double[n];
        foreach(var (g,t) in slots)for(int j=0;j<n;j++)mean[j]+=target[g][(t+1)*n+j]/slots.Length;
        var response=FitRows(rng,[width,64,n],steps,slots.Length,(i,x,y)=>{
            var (g,t)=slots[i];fit[g].Features.AsSpan(t*width,width).CopyTo(x);
            target[g].AsSpan((t+1)*n,n).CopyTo(y);
        },.0015f);
        var answer=new Thinker(response);var read=new Thinker(judge);
        double loss=0,baseline=0,win=0,prior=0;int count=0;
        double avg=fit.Average(g=>g.Result);
        foreach(var game in held)
        {
            var actual=Targets(game,true);
            for(int t=0;t<game.Steps-1;t+=3)
            {
                game.Features.AsSpan(t*width,width).CopyTo(answer.Input);
                answer.Think().CopyTo(read.Input,0);
                for(int j=0;j<n;j++)
                {
                    loss+=Math.Pow(actual[(t+1)*n+j]-answer.Output[j],2);
                    baseline+=Math.Pow(actual[(t+1)*n+j]-mean[j],2);
                }
                win+=Math.Pow(read.Think()[0]-game.Result,2);prior+=Math.Pow(avg-game.Result,2);count++;
            }
        }
        double[] horizon=sum.Select(x=>1/Math.Max(1e-6,1-x/samples)).ToArray();
        double[] sd=second.Select((v,j)=>Math.Sqrt(Math.Max(0,v/samples-Math.Pow(sum[j]/samples,2)))).ToArray();
        return new(teacher,response,judge,horizon,sd,loss/count/n,baseline/count/n,win/count,prior/count,clock,sig);
    }
}
