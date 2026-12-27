using System;
using System.Linq;

namespace Sandbrain;

/// <summary>Mini-batch training with a caller-defined loss, using the same graph, gradients and optimizer as PPO.</summary>
public sealed class BatchLearner
{
	internal Network Net { get; }
	readonly Network.Tape tape;
	readonly Network.Tape[] single;
	readonly NeuralNet spec;
	int rows;
	public int Capacity => tape.Capacity;
	public int Inputs => spec.Sees.Total;
	public int Outputs => spec.Decides.Total;
	public float[] Input => tape.Input;
	public float[] OutputGradient => tape.OutputError;
	public float[] Prediction => tape.Output;

	public BatchLearner( NeuralNet net, int capacity )
	{
		if ( net.Remembers != 0 || net.Spread is not null ) throw new ArgumentException( "Use a stateless network and pre-scaled observations." );
		if ( capacity < 1 ) throw new ArgumentOutOfRangeException( nameof( capacity ) );
		spec = net;
		Net = new( net );
		tape = new( Net, capacity );
		single = [tape];
	}

	/// <summary>Fill Input first. The first count rows of Prediction are valid until the next call.</summary>
	public float[] Predict( int count )
	{
		if ( count < 1 || count > Capacity ) throw new ArgumentOutOfRangeException( nameof( count ) );
		Array.Clear( OutputGradient, 0, count * Outputs );
		return Net.Forward( tape, rows = count );
	}

	/// <summary>Supply derivatives of the sum of per-example losses. This averages once over rows, clips, then applies Adam.</summary>
	public double Update( float rate, float clip = 1f ) => UpdatePrefix( Net.Parameters.Length, rate, clip );

	// An initially fixed suffix can implement a loss projection such as identity on an unrolled state.
	internal double UpdatePrefix( int trainable, float rate, float clip = 1f )
	{
		if ( rows == 0 || !(rate > 0f && float.IsFinite( rate ) && clip > 0f) ) throw new InvalidOperationException( "Call Predict and provide a positive learning rate and clip." );
		Net.Backward( tape, rows );
		Array.Clear( tape.Gradient, trainable, tape.Gradient.Length - trainable );
		float scale = 1f / rows;
		for ( int i = 0; i < tape.Gradient.Length; i++ ) tape.Gradient[i] *= scale;
		double squared = 0;
		for ( int s = 0; s < Net.Slices; s++ ) squared += Net.SumSlice( single, s );
		if ( !double.IsFinite( squared ) ) throw new ArithmeticException( "Non-finite gradient" );
		Net.BeginStep();
		for ( int s = 0; s < Net.Slices; s++ ) Net.StepSlice( tape, s, rate, squared, clip );
		Net.Changed();
		double norm = Math.Sqrt( squared );
		rows = 0;
		return norm;
	}

	public NeuralNet Snapshot() => new NeuralNet( Net.Plan, Net.Parameters ).Taught( spec.Sees, spec.Decides, spec.Rules );

	/// <summary>Keep the exact weights with Adam's moments and step count. A regular Snapshot is enough for inference.</summary>
	public byte[] Keep() => Snapshot().Save( new Label { Name = "Batch learner" }, true,
		Net.Pieces( "batch" ).Skip( 1 ).Select( x => (x.Item1, new[] { x.Item2.Length }, x.Item2) ) );

	/// <summary>Start with a fresh workspace of the requested capacity and continue from a completed optimizer step.</summary>
	public static BatchLearner Resume( byte[] state, int capacity )
	{
		var parts = Package.Open( state );
		var learner = new BatchLearner( NeuralNet.Load( parts ), capacity );
		foreach ( var (name, buffer) in learner.Net.Pieces( "batch" ).Skip( 1 ) )
		{
			if ( !parts.Pieces.TryGetValue( name, out var saved ) || saved.All.Length != buffer.Length ||
				saved.All.GetType() != buffer.GetType() || saved.Shape.Length != 1 )
				throw new ArgumentException( "Expected a training checkpoint with " + name );
			Array.Copy( saved.All, buffer, buffer.Length );
		}
		return learner;
	}

}
