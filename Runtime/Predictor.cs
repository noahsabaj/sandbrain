using System;
using Float4=System.Numerics.Vector4;

namespace Sandbrain;

// The rollout loop repeatedly evaluates small, immutable two-layer networks.
// Verify their graph once. Other graphs keep using the general interpreter.
internal sealed class Predictor
{
    readonly Thinker other;
    readonly NeuralNet.Layer first,last;
    readonly Float4[] scratch;
    readonly float[] hidden,output;
    readonly Float4[] scalar;
    internal readonly float[] Input;

    internal Predictor(NeuralNet net)
    {
        var layers=net.Layers;
        if(!net.SingleHiddenLayer)
        {
            other=new Thinker(net);Input=other.Input;return;
        }
        first=layers[0];last=layers[1];
        scratch=new Float4[Math.Max(first.Biases.Length,last.Biases.Length)];
        Input=new float[first.From];hidden=new float[first.To];output=new float[last.To];
        // A scalar output previously computed fifteen padding values as well.
        if(last.To==1)
        {
            scalar=new Float4[last.From/4];
            for(int j=0;j<scalar.Length;j++)
            {
                int at=16*j;
                scalar[j]=new Float4(last.Weights[at].X,last.Weights[at+4].X,last.Weights[at+8].X,last.Weights[at+12].X);
            }
        }
    }
    internal float[] Think()
    {
        if(other!=null)return other.Think();
        var sums=scratch.AsSpan(0,first.Biases.Length);
        first.Biases.AsSpan().CopyTo(sums);
        Fast.AddInputs(Input,first.Weights,0,first.From,sums);
        return Finish();
    }
    internal float[] Step(ReadOnlySpan<float> dense,ReadOnlySpan<int> active)
    {
        if(other!=null || dense.Length%4!=0)
        {
            dense.CopyTo(Input);Input.AsSpan(dense.Length).Clear();
            foreach(int index in active)Input[index]=1;
            return Think();
        }
        Fast.AddActive(first,dense,active,scratch);
        return Finish();
    }
    float[] Finish()
    {
        if(scalar!=null)
        {
            var sum=new Float4(last.Biases[0].X,0,0,0);
            for(int j=0;j<scalar.Length;j++)
                sum=Float4.FusedMultiplyAdd(scalar[j],Fast.Tanh(scratch[j]),sum);
            output[0]=(sum.X+sum.Y)+(sum.Z+sum.W);
        }
        else
        {
            for(int j=0;j<hidden.Length;j+=4)Fast.Tanh(scratch[j/4]).CopyTo(hidden,j);
            var sums=scratch.AsSpan(0,last.Biases.Length);
            last.Biases.AsSpan().CopyTo(sums);
            Fast.AddInputs(hidden,last.Weights,0,last.From,sums);
            int k=0;
            for(;k+4<=output.Length;k+=4)sums[k/4].CopyTo(output,k);
            for(;k<output.Length;k++)output[k]=sums[k/4][k%4];
        }
        return output;
    }
}

static partial class Fast
{
    // The final part is one-hot. Accumulate the chosen columns only, preserving
    // the four reduction lanes and the original unaligned tail exactly.
    internal static void AddActive(NeuralNet.Layer layer,ReadOnlySpan<float> dense,
        ReadOnlySpan<int> indices,Span<Float4> result)
    {
        int tail=layer.From&~3;
        for(int b=0;b<layer.Biases.Length;b+=4)
        {
            var w=layer.Weights.AsSpan(b*layer.From,4*layer.From);
            Sixteen a=new(layer.Biases.AsSpan(b,4)),c=default,d=default,e=default;
            DensePart(dense,w,ref a,ref c,ref d,ref e);
            foreach(int i in indices)
            {
                var col=w.Slice(i*4,4);
                switch(i>=tail?0:i&3)
                {
                    case 0:a.Add(col,Float4.One);break;
                    case 1:c.Add(col,Float4.One);break;
                    case 2:d.Add(col,Float4.One);break;
                    default:e.Add(col,Float4.One);break;
                }
            }
            a.Add(c);d.Add(e);a.Add(d);a.Store(result.Slice(b,4));
        }
    }
}
