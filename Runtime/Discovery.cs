using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>One gated policy with an optional learned answer or action-conditioned rollout.
/// The predictive mechanisms use ordinary Plan instructions, including at inference.</summary>
public static class Discovery
{
    public static Plan Recurrent( int senses, int first, int second, int state, int actions )
        => Plastic.Programmed( senses, first, second, state, actions );

    // Keep the original action scores exactly when adding new signals. The caller can
    // optimize the wider output matrix without moving the coordinate system of a predictor.
    static NeuralNet Attach( NeuralNet actor, string title, Func<Plan,Block,List<float>,Block[]> branch )
    {
        var p = Plan.From( actor.Plan.ToString(), title );
        var last = p.made[^1];
        if ( last.Op != Op.Layer || last.Number != p.made.Count-1 || last.From.Length != 1 ||
            last.Size != actor.Decides.Total || last.From[0].Length != actor.Plan.Mind.Length )
            throw new ArgumentException( "Use an independent final layer with one complete input." );
        var width = last.From[0].Length;
        var saved = actor.GetParameters();
        int start = saved.Length - last.Size*(width+1);
        var values = new List<float>( saved[..start] );
        p.made.RemoveAt( p.made.Count-1 );
        var signals = branch( p, last.From[0], values );
        var read = p.Join( [last.From[0], .. signals] );
        p.Layer( read, last.Size );
        int more = read.Length-width;
        var zero = new float[more];
        for ( int o=0; o<last.Size; ++o )
        {
            values.AddRange( saved.AsSpan( start+o*width, width ) );
            values.AddRange( zero );
        }
        values.AddRange( saved[^last.Size..] );
        if ( !values.All( float.IsFinite ) ) throw new ArithmeticException( "Nonfinite model" );
        return new NeuralNet( p, values.ToArray() ).Taught( actor.Sees, actor.Decides, actor.Rules ).Taking( actor.Middle, actor.Spread );
    }

    static Block Apply( Plan p, Block source, NeuralNet network, List<float> weights, bool nonlinear )
    {
        if ( network.Remembers != 0 || network.Middle != null || network.Layers[0].From != source.Length ||
            network.Plan.ToString() != Plan.Usual( [source.Length, .. network.Layers.Select( l=>l.To )] ).ToString() )
            throw new ArgumentException( "Use a dense network with tanh hidden units." );
        weights.AddRange( network.GetParameters() );
        for ( int i=0; i<network.Layers.Length; ++i )
        {
            source = p.Layer( source, network.Layers[i].To );
            if ( nonlinear || i+1<network.Layers.Length ) source=p.Tanh( source );
        }
        return source;
    }

    /// <summary>Compute answers from the player's own present features. The question
    /// generator sees future experience during fitting only and is never exported.</summary>
    public static NeuralNet Predictive( NeuralNet actor, NeuralNet answers )
        => Attach( actor, "learned questions", ( p, h, w )=> [Apply( p,h,answers,w,false )] );

    /// <summary>Re-evaluate every candidate action sequence at each legal decision. No
    /// command is compulsory. All predictions start at the same learned latent state.</summary>
    public static NeuralNet Imagine( NeuralNet actor, NeuralNet encoder, NeuralNet changes,
        NeuralNet outcome, byte[][] candidates, int depth )
    {
        int z = encoder.Decides.Total;
        var sizes = actor.Decides.Lengths;
        if ( depth < 1 || candidates.Length < 2 || candidates.Any( c=>c.Length < depth*sizes.Length ) ||
            changes.Remembers != 0 || changes.Middle != null || changes.Layers.Length != 2 ||
            changes.Layers[0].From != z+actor.Decides.Total || changes.Decides.Total != z ||
            outcome.Decides.Total != 1 ||
            changes.Plan.ToString()!=Plan.Usual([z+actor.Decides.Total,changes.Layers[0].To,z]).ToString() )
            throw new ArgumentException("Expected residual dynamics on latent state and one-hot commands.");
        var parameters = changes.GetParameters();
        int input=changes.Layers[0].From, hidden=changes.Layers[0].To;
        return Attach( actor, $"imagination {candidates.Length} x {depth}", (p,h,weights)=>
        {
            var start=Apply(p,h,encoder,weights,true);
            var future=new List<Block>();
            foreach ( var sequence in candidates )
            {
                var state=start;
                for ( int t=0; t<depth; t++ )
                {
                    // Folding a known one-hot command into the first bias implements
                    // the same transition function at every depth and across all paths.
                    for ( int i=0; i<hidden; i++ ) weights.AddRange( parameters.AsSpan( i*input,z ) );
                    for ( int i=0; i<hidden; i++ )
                    {
                        float sum=parameters[hidden*input+i];
                        int pos=z;
                        for ( int j=0; j<sizes.Length; j++ )
                        {
                            int at=sequence[t*sizes.Length+j];
                            if ( at>=sizes[j] ) throw new ArgumentException( "Command out of range" );
                            sum+=parameters[i*input+pos+at];
                            pos+=sizes[j];
                        }
                        weights.Add( sum );
                    }
                    weights.AddRange( parameters.AsSpan( (input+1)*hidden ) );
                    state=p.Add( state,p.Layer( p.Tanh( p.Layer( state,hidden ) ),z ) );
                }
                future.Add( p.Add( state,start,-1 ) );
                future.Add( Apply( p,state,outcome,weights,false ) );
            }
            return future.ToArray();
        } );
    }

    /// <summary>For a shallower or action-shuffled simulator, transfer the trained output layer.</summary>
    public static NeuralNet Readout( NeuralNet target, NeuralNet from )
    {
        if ( target.Plan.Mind.Length != from.Plan.Mind.Length || !from.Decides.SequenceEqual(target.Decides) )
            throw new ArgumentException("Incompatible readout");
        var weights = target.GetParameters();
        int n=(target.Plan.Mind.Length+1)*target.Decides.Total;
        from.GetParameters().AsSpan()[^n..].CopyTo( weights.AsSpan()[^n..] );
        return With( target,weights );
    }

    /// <summary>Apply a gain to the additional evidence only, optionally cycling entire
    /// branches. A zero gain leaves the observer and recurrent state untouched.</summary>
    public static NeuralNet Intervene( NeuralNet net, int original, int paths, float gain, int shift=0, bool pool=false, bool omitValue=false )
    {
        int width=net.Plan.Mind.Length, extra=width-original;
        if ( original<=0 || extra<=0 || paths<1 || extra%paths!=0 || !float.IsFinite(gain) || shift<0 )
            throw new ArgumentException("Expected equally sized paths in the appended features.");
        var values=net.GetParameters();
        int offset=values.Length-net.Decides.Total*(width+1)+original;
        var copy = new float[extra];
        for ( int row=0; row<net.Decides.Total; row++,offset+=width )
        {
            values.AsSpan(offset,extra).CopyTo(copy);
            int size=extra/paths;
            for ( int j=0; j<extra; ++j )
            {
                float w=copy[(j+shift%paths*size)%extra];
                if ( pool )
                {
                    w=0;
                    for ( int k=0; k<paths; k++ ) w+=copy[k*size+j%size]/paths;
                }
                values[offset+j]=omitValue && j%size==size-1 ? 0 : gain*w;
            }
        }
        return With(net,values);
    }
    static NeuralNet With( NeuralNet n, float[] w ) => new NeuralNet(n.Plan,w).Taught(n.Sees,n.Decides,n.Rules).Taking(n.Middle,n.Spread);
}
