using System;
using System.Linq;

namespace Sandbrain;

public static partial class DiscoveryFit
{
    public sealed record ChoiceTest(int Positions,int Overrides,double Mse,double NullMse,
        double EstimatedGain,double BestPossible,double ChangeAtLastStep,double ChangeAtFirstStep);
    public sealed record Comparison(FutureValue Evaluator,int Update,double Scale,
        ChoiceTest Selection,ChoiceTest Independent);

    // Learn a state-dependent direction in the space of imagined effects. The
    // context can change which effects are valuable but is common to siblings.
    static Plan UtilityGraph(int shared,int evidence,int units)
    {
        var plan=new Plan(shared+evidence,"relative utility of an imagined trajectory");
        var context=plan.Tanh(plan.Layer(plan.Seen[..shared],units));
        var branch=plan.Tanh(plan.Layer(plan.Seen[shared..],units));
        plan.Layer(plan.Join(branch,plan.Times(context,branch)),1);
        return plan;
    }

    // The squared residual after removing the shared mean is equivalent to
    // squared error on all pairwise value differences up to a constant factor.
    internal static double Contrast(ReadOnlySpan<float> prediction,ReadOnlySpan<float> label,
        Span<float> gradient)
    {
        if(prediction.Length<2 || prediction.Length!=label.Length || gradient.Length!=label.Length)
            throw new ArgumentException("Expected aligned alternatives.");
        float mean=0;
        for(int j=0;j<label.Length;j++)mean+=prediction[j]-label[j];
        mean/=prediction.Length;double loss=0;
        for(int j=0;j<label.Length;j++)
        {
            float error=prediction[j]-label[j]-mean;
            gradient[j]=error;loss+=error*error;
        }
        return loss;
    }
    // Multi-horizon labels are discounted match-only critic estimates until
    // termination. No combat statistics or opponent IDs enter the loss.
    static float Target(FutureExamples data,int row,int branch,ReadOnlySpan<float> weights)
    {
        var q=data.targets.AsSpan((row*data.Paths+branch)*data.Labels,data.Labels);
        float v=0;for(int j=0;j<q.Length;j++)v+=weights[j]*q[j];
        return v;
    }
    static void CheckPair(FutureExamples fit,FutureExamples check)
    {
        if(ReferenceEquals(fit,check) || fit.Parent!=check.Parent || fit.WorldId!=check.WorldId ||
           fit.Paths!=check.Paths || fit.Labels!=check.Labels || !fit.Groups.SequenceEqual(check.Groups))
            throw new ArgumentException("Expected separate aligned archives.");
    }
    public static Comparison LearnValue(FutureExamples fit,FutureExamples select,FutureExamples independent,
        Evidence kind,float[] weights,int seed,int steps=3500,int units=64,float minimum=0)
    {
        CheckPair(fit,select);CheckPair(fit,independent);CheckPair(select,independent);
        if(weights.Length!=fit.Labels || !weights.All(x=>float.IsFinite(x)&&x>=0) ||
            !(weights.Sum()>0) || steps<1 || units<1 || !float.IsFinite(minimum) || minimum<0)
            throw new ArgumentException("Check target horizons and training settings.");
        float total=weights.Sum();weights=weights.Select(x=>x/total).ToArray();
        int paths=fit.Paths,dim=fit.InputSize,batch=64;
        var rng=new Random(seed);
        var trainer=new BatchLearner(new NeuralNet(UtilityGraph(fit.Common,fit.Extra,units),rng),batch*paths);
        var labels=new float[batch*paths];var baseData=new float[paths];
        double sum=0;
        for(int i=0;i<fit.Count;i++)
        {
            float avg=0;
            for(int b=0;b<paths;b++)avg+=(baseData[b]=Target(fit,i,b,weights))/paths;
            for(int b=0;b<paths;b++)sum+=Math.Pow(baseData[b]-avg,2);
        }
        float scale=(float)Math.Sqrt(sum/fit.Count/paths);
        if(!(scale>1e-7f && float.IsFinite(scale)))throw new ArgumentException("No useful contrast between alternatives.");
        void Load(BatchLearner net,FutureExamples set,int slot,int index)
        {
            if(set.steps[index]<=0)throw new InvalidOperationException("Unfilled archive row.");
            int start=slot*paths*dim;
            var shared=net.Input.AsSpan(start,set.Common);
            set.Context(shared,index);
            for(int b=0;b<paths;b++)
            {
                int j=slot*paths+b;
                var input=net.Input.AsSpan(j*dim,dim);
                if(b!=0)shared.CopyTo(input);
                set.Example(input[set.Common..],index,b,kind);
                labels[j]=Target(set,index,b,weights)/scale;
            }
        }
        ChoiceTest Evaluate(BatchLearner net,FutureExamples set,int count)
        {
            int changes=0;double gain=0,maxGain=0,first=0,last=0,loss=0,blank=0;
            for(int i=0;i<count;i+=batch)
            {
                int n=Math.Min(count-i,batch);
                for(int j=0;j<n;j++)Load(net,set,j,(i+j)*set.Count/count);
                var p=net.Predict(n*paths);
                for(int g=0;g<n;g++)
                {
                    int index=(i+g)*set.Count/count;
                    var pred=p.AsSpan(g*paths,paths);var y=labels.AsSpan(g*paths,paths);
                    loss+=Contrast(pred,y,net.OutputGradient.AsSpan(g*paths,paths));
                    float average=0,top=y[0];
                    foreach(float t in y){average+=t/paths;top=Math.Max(top,t);}
                    foreach(float t in y)blank+=Math.Pow(t-average,2);
                    int pick=FutureValue.Decide(pred,minimum);
                    if(pick!=0)changes++;
                    gain+=(y[pick]-y[0])*scale;maxGain+=(top-y[0])*scale;
                    var q=set.targets.AsSpan(index*paths*weights.Length,paths*weights.Length);
                    first+=q[pick*weights.Length]-q[0];
                    last+=q[(pick+1)*weights.Length-1]-q[weights.Length-1];
                }
            }
            return new(count,changes,loss/count/paths,blank/count/paths,
                gain/count,maxGain/count,last/count,first/count);
        }
        double best=double.PositiveInfinity;NeuralNet picked=null;int epoch=0;
        for(int i=1;i<=steps;i++)
        {
            for(int g=0;g<batch;g++)Load(trainer,fit,g,rng.Next(fit.Count));
            var y=trainer.Predict(paths*batch);
            for(int g=0;g<batch;g++)
                Contrast(y.AsSpan(g*paths,paths),labels.AsSpan(g*paths,paths),trainer.OutputGradient.AsSpan(g*paths,paths));
            trainer.Update(.0023f*(1-.90f*i/steps));
            if(i!=steps && i%400!=0 && i!=100)continue;
            var test=Evaluate(trainer,select,Math.Min(4096,select.Count));
            if(test.Mse<best){best=test.Mse;picked=trainer.Snapshot();epoch=i;}
        }
        if(picked==null)throw new ArithmeticException("No finite scoring model.");
        var winner=new BatchLearner(picked,batch*paths);
        return new(new FutureValue(picked,kind,minimum),epoch,scale,
            Evaluate(winner,select,select.Count),Evaluate(winner,independent,independent.Count));
    }
}
