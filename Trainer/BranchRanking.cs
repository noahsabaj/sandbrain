using System;
using System.Linq;

namespace Sandbrain;

public static partial class DiscoveryFit
{
    public sealed record Alternative(float[] Position,float[] Endpoint,byte[] Choice,int Steps,float Value,int Result);
    public sealed record Ranking(NeuralNet Network,int Epoch,double HeldMse,double NullMse);

    public static Ranking LearnRanking(Lookahead policy,int[] sizes,Alternative[][] learn,
        Alternative[][] validate,int seed,int steps=500)
    {
        policy.Validate(sizes);
        int n=policy.World.Width,width=3*n+sizes.Sum()+2,paths=policy.Paths;
        if(learn.Length<2 || validate.Length<2 || steps<1 || policy.Rank!=null)
            throw new ArgumentException("Expected distinct fitting and selection samples.");
        float[] Encode(Alternative[] group)
        {
            if(group.Length!=paths)throw new ArgumentException("Incomplete decision group.");
            var rows=new float[(width+1)*paths];float mean=(float)group.Average(x=>x.Result);
            for(int i=0;i<group.Length;i++)
            {
                var a=group[i];
                if(a.Position.Length!=2*n || !group[0].Position.AsSpan().SequenceEqual(a.Position) ||
                   a.Endpoint.Length!=n || a.Steps<1 || a.Steps>policy.Limit || a.Result is < -1 or >1 ||
                   a.Choice.Length!=sizes.Length || !float.IsFinite(a.Value) || !a.Endpoint.All(float.IsFinite) ||
                   !a.Position.All(float.IsFinite))throw new ArgumentException("Incompatible branches.");
                Lookahead.Branch(rows.AsSpan(i*width,width),a.Position,a.Endpoint,sizes,a.Choice,
                    a.Value,(float)a.Steps/policy.Limit);
                rows[paths*width+i]=a.Result-mean;
            }
            return rows;
        }
        var fit=learn.Select(Encode).ToArray();var test=validate.Select(Encode).ToArray();
        var rng=new Random(seed);
        int batch=64,total=batch*paths;
        var rank=new BatchLearner(new NeuralNet([width,24,1],rng.Next()),total);
        var selected=new float[batch][];
        // Center within each fork. Shared easy/hard positions give no reward
        // for a preference unless changing the action changed the outcome.
        double Pass(float[][] items,int start,bool train)
        {
            int groups=train?batch:Math.Min(batch,items.Length-start);
            for(int i=0;i<groups;i++)
            {
                var row=selected[i]=items[train?rng.Next(items.Length):start+i];
                Array.Copy(row,0,rank.Input,i*paths*width,paths*width);
            }
            var pred=rank.Predict(groups*paths);
            double sum=0;
            for(int i=0;i<groups;i++)
            {
                float avg=0;
                for(int b=0;b<paths;b++)avg+=pred[i*paths+b]/paths;
                for(int b=0;b<paths;b++)
                {
                    int j=i*paths+b;
                    float e=pred[j]-avg-selected[i][paths*width+b];
                    rank.OutputGradient[j]=e;sum+=e*e;
                }
            }
            return sum;
        }
        double baseline=test.Average(row=>row.Skip(paths*width).Average(t=>(double)t*t)),best=double.PositiveInfinity;
        NeuralNet winner=null;int iteration=0;
        for(int step=1;step<=steps;step++)
        {
            Pass(fit,0,true);rank.Update(.0018f*(1-.85f*step/steps));
            if(step%25!=0 && step!=steps)continue;
            double error=0;
            for(int j=0;j<test.Length;j+=batch)error+=Pass(test,j,false);
            error/=test.Length*paths;
            if(error<best){iteration=step;best=error;winner=rank.Snapshot();}
        }
        if(winner==null)throw new ArithmeticException("Non-finite rank fit");
        return new(winner,iteration,best,baseline);
    }
}
