using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// What a neural network knows: how it thinks, and all of its weights. It never changes, so any number of characters can use the same
/// one, on any number of threads. Each of them has a <see cref="Thinker"/> of their own to think with.
/// </summary>
public sealed class NeuralNet
{
	/// <summary>How it thinks, step by step.</summary>
	public Plan Plan { get; }

	/// <summary>
	/// What it was taught to see and to decide, and the version of the game's rules. They're kept with it, so it can tell when it doesn't fit.
	/// </summary>
	public Parts Sees { get; private init; }
	public Parts Decides { get; private init; }
	public string Rules { get; private init; }

	/// <summary>How many numbers it takes to remember everything.</summary>
	public int Remembers => Plan.Remembers;

	/// <summary>
	/// The usual middle and spread of each number it was taught to see. It takes them in at whatever size they come, and works from how
	/// far each is from its middle, compared with its spread. Null if they're about the right size already.
	/// </summary>
	public float[] Middle { get; private init; }
	public float[] Spread { get; private init; }
	internal float[] Over { get; private init; }

	/// <summary>One layer's weights, four outputs at a time in the order that <see cref="Fast"/> wants them, with room for a multiple of sixteen.</summary>
	internal sealed class Layer( int from, int to, Float4[] weights = null, Float4[] biases = null )
	{
		public readonly int From = from, To = to;
		public readonly Float4[] Weights = weights ?? new Float4[from * Fast.Room( to )], Biases = biases ?? new Float4[Fast.Room( to )];
	}
	internal readonly Layer[] Layers;
	bool? simple;
	// Validation is invariant across all the Thinkers a frozen opponent creates.
	internal bool SingleHiddenLayer => simple ??= Layers.Length==2 && Middle==null &&
		Layers[0].To%4==0 && Plan.ToString()==Sandbrain.Plan.Usual(
			[Layers[0].From,Layers[0].To,Layers[1].To]).ToString();

	/// <summary>A network that knows nothing yet, with random weights.</summary>
	public NeuralNet( int[] sizes, int seed, int memory = 0, int notes = 0 ) : this( Plan.Usual( sizes, memory, notes ), new Random( seed ) ) { }

	/// <summary>One that thinks some other way, and knows nothing yet.</summary>
	/// <param name="last">How large the last layer's weights are, next to all the others. If they're small, a fresh network has no strong opinions.</param>
	public NeuralNet( Plan plan, Random luck, float last = 0.1f ) : this( plan, (float[])null )
	{
		foreach ( var l in Layers )
		{
			var scale = (l == Layers[^1] ? last : 1f) / MathF.Sqrt( l.From );
			for ( var i = 0; i < l.From; i++ )
				for ( var o = 0; o < l.To; o++ )
					l.Weights[Fast.At( i, o / 4, l.From )][o % 4] = Fast.Unsteady( luck ) * scale;
		}
		foreach ( var (layer, x, by) in plan.Leans )
			for ( var o = x.At; o < x.At + x.Length; o++ )
			{
				// Some memories start out fleeting, and others last for a thousand steps. If they all faded quickly to begin with, nothing from
				// long ago would be left to learn from
				var l = Layers[layer];
				l.Biases[o / 4][o % 4] = by ?? -MathF.Log( MathF.Pow( Plan.Longest, luck.NextSingle() ) );
				for ( var i = 0; i < l.From && by is not null; i++ ) l.Weights[Fast.At( i, o / 4, l.From )][o % 4] *= 0.1f;
			}
	}

	/// <param name="sizes">Inputs, then each hidden layer, then outputs.</param>
	/// <param name="parameters">For each layer, the weights of each output in turn, then the biases.</param>
	/// <param name="memory">How many numbers it can remember, and how many pages of notes. See <see cref="Plan.Usual"/>.</param>
	public NeuralNet( int[] sizes, float[] parameters, int memory = 0, int notes = 0 ) : this( Plan.Usual( sizes, memory, notes ), parameters ) { }

	public NeuralNet( Plan plan, float[] parameters )
	{
		(Plan, Sees, Decides, Rules) = (plan, plan.Seen.Length, plan.Out.Length, "");
		Layers = plan.Layers.Select( s => new Layer( s.From, s.To ) ).ToArray();
		if ( parameters is not null ) Exchange( parameters, true );
	}

	/// <summary>The same, apart from what's given.</summary>
	NeuralNet( NeuralNet like, Layer[] layers )
	{
		(Plan, Sees, Decides, Rules, Middle, Spread, Over) = (like.Plan, like.Sees, like.Decides, like.Rules, like.Middle, like.Spread, like.Over);
		Layers = layers;
	}

	/// <summary>What this one was taught, about the same inputs, by other weights or another plan.</summary>
	internal NeuralNet Rebuilt( Plan plan, float[] parameters, Parts decides = null ) => new NeuralNet( plan, parameters ).Taught( Sees, decides ?? Decides, Rules ).Taking( Middle, Spread );

	/// <summary>The same network, with names for what it was taught.</summary>
	public NeuralNet Taught( Parts sees, Parts decides, string rules = "" )
	{
		if ( sees.Total != Plan.Seen.Length || decides.Total != Plan.Out.Length ) throw new ArgumentException( $"It has {Plan.Seen.Length} inputs and {Plan.Out.Length} outputs, and that's {sees.Total} and {decides.Total}" );
		return new( this, Layers ) { Sees = [.. sees], Decides = [.. decides], Rules = rules };
	}

	/// <summary>Make sure it was taught to see and to decide just this, by these rules. If it wasn't, this says what's different.</summary>
	/// <param name="rules">The version of the game's rules now, or null if it doesn't matter.</param>
	public NeuralNet For( Parts sees, Parts decides, string rules = null )
	{
		if ( rules is not null && rules != Rules ) throw new ArgumentException( $"This network was taught with other rules: they were {(Rules == "" ? "not given a version" : Rules)}, and now they're {rules}" );
		foreach ( var (what, difference) in new[] { ("sees", Parts.Difference( Sees, sees )), ("decides", Parts.Difference( Decides, decides )) } )
			if ( difference is not null ) throw new ArgumentException( $"This network was taught something else. What it {what} has changed: {difference}" );
		return this;
	}

	/// <summary>The same network, for numbers that come in at another size.</summary>
	public NeuralNet Taking( float[] middle, float[] spread )
	{
		if ( spread is null or [] || (middle.All( m => m == 0f ) && spread.All( s => s == 1f )) ) (middle, spread) = (null, null);
		return new( this, Layers ) { Middle = middle, Spread = spread, Over = spread?.Select( s => 1f / s ).ToArray() };
	}

	// --- Saving and loading ---

	public float[] GetParameters()
	{
		var parameters = new float[Plan.Start( Layers.Length )];
		Exchange( parameters, false );
		return parameters;
	}

	void Exchange( float[] all, bool take )
	{
		if ( all.Length != Plan.Start( Layers.Length ) )
			throw new ArgumentException( "That isn't how many weights a network of this size has" );
		var start = 0;
		foreach ( var l in Layers )
			foreach ( var (mine, inputs) in new[] { (l.Weights, l.From), (l.Biases, 1) } )
			{
				for ( var o = 0; o < l.To; o += 4 )
				{
					// Four outputs' weights at a time, or however many are left
					var rows = all.AsSpan( start + o * inputs, Math.Min( 4, l.To - o ) * inputs );
					for ( int i = 0, at = Fast.At( 0, o / 4, inputs ); i < inputs; i++, at += 4 )
						if ( take ) mine[at] = new( rows[i], One( rows, i + inputs ), One( rows, i + inputs * 2 ), One( rows, i + inputs * 3 ) );
						else for ( var part = 0; i + part * inputs < rows.Length; part++ ) rows[i + part * inputs] = mine[at][part];
				}
				start += inputs * l.To;
			}
		if ( !all.All( float.IsFinite ) ) throw new ArgumentException( "Some of its weights aren't numbers any more, so it can't be used" );
		static float One( ReadOnlySpan<float> rows, int at ) => at < rows.Length ? rows[at] : 0f;
	}

	/// <summary>
	/// A short name for this network, worked out from how it thinks, what it was taught to see and decide, and its weights as finely as a file
	/// keeps them. Two that differ in any of that have different ones. Write it in a recording, and it's always known who somebody was playing against.
	/// </summary>
	public string Id
	{
		get
		{
			if ( id is not null ) return id;
			using var all = new MemoryStream();
			using var to = new BinaryWriter( all );
			to.Write( $"{Sees}; {Decides}; {Plan}" );
			foreach ( var (name, shape, numbers) in Pieces( exact: false ) )
			{
				var bytes = new byte[Buffer.ByteLength( numbers )];
				Buffer.BlockCopy( numbers, 0, bytes, 0, bytes.Length );
				to.Write( $"{name} {string.Join( " by ", shape )}" );
				to.Write( bytes );
			}
			to.Flush();
			return id = Package.Print( all.ToArray() );
		}
	}
	string id;

	/// <summary>Everything it knows, by name. Each layer has a row of weights for each of its outputs, and then the biases.</summary>
	internal IEnumerable<(string Name, int[] Shape, Array All)> Pieces( bool exact )
	{
		var (all, start) = (GetParameters(), 0);
		for ( var l = 0; l < Layers.Length; l++ )
			foreach ( var (what, shape) in new[] { ("weight", new[] { Layers[l].To, Layers[l].From }), ("bias", [Layers[l].To]) } )
			{
				var numbers = all.AsSpan( start, shape.Aggregate( 1, ( a, n ) => a * n ) ).ToArray();
				yield return ($"player.{l}.{what}", shape, exact ? numbers : Package.Brief( numbers ));
				start += numbers.Length;
			}
		if ( Spread is not null ) foreach ( var (what, numbers) in new[] { ("middle", Middle), ("spread", Spread) } ) yield return ($"player.{what}", [numbers.Length], numbers);
	}

	/// <summary>Everything it knows as a file, with a label that says who it is. The label's told what the network was taught, and its id.</summary>
	/// <param name="exact">Keep every weight in full. Otherwise they're 16-bit, which is half the size and as fine as they need to be.</param>
	public byte[] Save( Label label, bool exact = false ) => Save( label, exact, [] );
	internal byte[] Save( Label label, bool exact, IEnumerable<(string, int[], Array)> more )
	{
		(label.Id, label.Sees, label.Decides, label.Rules, label.Plan) = (Id, Sees, Decides, Rules, Plan);
		return Package.Seal( label, Pieces( exact ).Concat( more ) );
	}

	/// <summary>Load one from its file, wherever that came from. If there's anything wrong with it, this says what. Then check that it's right for the game with <see cref="For"/>.</summary>
	public static NeuralNet Load( byte[] file ) => Load( Package.Open( file ) );
	internal static NeuralNet Load( (Label Label, Dictionary<string, (int[] Shape, Array All)> Pieces) package )
	{
		var (label, pieces) = package;
		float[] Get( string name ) => pieces.TryGetValue( name, out var x ) && x.All is float[] all ? all : null;
		NeuralNet net = null;
		try
		{
			var weights = Enumerable.Range( 0, label.Plan.Layers.Length ).SelectMany( l => Get( $"player.{l}.weight" ).Concat( Get( $"player.{l}.bias" ) ) ).ToArray();
			net = new NeuralNet( label.Plan, weights ).Taught( label.Sees, label.Decides, label.Rules ).Taking( Get( "player.middle" ), Get( "player.spread" ) );
		}
		catch ( Exception e ) { throw new ArgumentException( $"{label.Name} {label.Version} doesn't fit together, so it can't be used: {e.Message}" ); }
		if ( net.Id != label.Id ) throw new ArgumentException( $"{label.Name} {label.Version} says it's {label.Id}, and it's really {net.Id}" );
		return net;
	}
}
