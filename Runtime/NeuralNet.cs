using System;
using System.Linq;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// A neural network that runs fast inside s&amp;box: tanh hidden layers and plain outputs.
/// Put numbers in <see cref="Input"/>, call <see cref="Think()"/>, and read <see cref="Output"/>.
/// To teach it while the game runs, use <see cref="NetTrainer"/> or <see cref="LiveClassifier"/>.
/// One network can serve many characters, as long as they take turns.
/// <para>
/// With some <see cref="Memory"/> it can also remember things from one thought to the next. What's
/// remembered is a list of numbers that each character keeps for itself.
/// </para>
/// </summary>
public sealed class NeuralNet
{
	public int[] Sizes { get; }

	/// <summary>How many numbers it keeps in mind between thoughts, in fours. 0 if it only ever thinks about now.</summary>
	public int Memory { get; }

	/// <summary>How many pages of notes it keeps, for facts that change. See <see cref="Notebook"/>.</summary>
	public int Notes { get; }

	/// <summary>How many numbers somebody using it needs room for, to remember everything.</summary>
	public int Remembers => Memory + Notes * Notebook.PageSize;

	/// <summary>Write what the network should look at here.</summary>
	public float[] Input => InputOf( 0 );

	/// <summary>The latest answer. Can be a few numbers longer than the last size, so don't rely on its Length.</summary>
	public float[] Output => OutputOf( 0 );

	/// <summary>What the last layer was working from in the latest thought: what it made of what it saw, then what it remembers.</summary>
	public ReadOnlySpan<float> OnItsMind => OnTheMindOf( 0 );

	/// <summary>
	/// How many characters can think at once. Three or four together take about half as long as one after another: write what each
	/// is looking at in <see cref="InputOf"/>, call <see cref="ThinkTogether"/>, and read <see cref="OutputOf"/>.
	/// </summary>
	public const int Seats = 4;
	public float[] InputOf( int seat ) => At( seat ).Values[0];
	public float[] OutputOf( int seat ) => At( seat ).Values[^1];
	public ReadOnlySpan<float> OnTheMindOf( int seat ) => (At( seat ).Joined ?? At( seat ).Values[^2]).AsSpan( 0, Layers[^1].From );

	/// <summary>One layer's weights, four outputs at a time in the order that <see cref="Fast"/> wants them, with room for a multiple of sixteen.</summary>
	internal sealed class Layer( int from, int to )
	{
		public readonly int From = from, To = to;
		public readonly Float4[] Weights = new Float4[from * ((to + 15) / 16 * 4)], Biases = new Float4[(to + 15) / 16 * 4];
	}

	/// <summary>Room for one character's thoughts: what goes into each layer and comes out of the last.</summary>
	internal sealed class Seat( NeuralNet net )
	{
		public readonly float[][] Values = [new float[net.Sizes[0]], .. net.Layers.Select( l => new float[l.Biases.Length * 4] )];
		public readonly Float4[][] Sums = net.Layers.Select( l => new Float4[l.Biases.Length] ).ToArray();
		public readonly float[] Joined = net.Remembers > 0 ? new float[net.Layers[^1].From] : null;
	}

	internal readonly Layer[] Layers;
	readonly Seat[] seats = new Seat[Seats];
	readonly float[][] only = new float[1][];

	/// <summary>Whether it's been changed to work with numbers of any size.</summary>
	bool unscaled;
	internal Seat At( int seat ) => seats[seat] ??= new Seat( this );

	/// <summary>A network that knows nothing yet, with random weights.</summary>
	public NeuralNet( int[] sizes, int seed, int memory = 0, int notes = 0 ) : this( sizes, null, memory, notes )
	{
		var random = new Random( seed );
		foreach ( var l in Layers )
		{
			// Start the last layer small, so a fresh network has no strong opinions
			var scale = (l == Layers[^1] ? 0.1f : 1f) / MathF.Sqrt( l.From );
			for ( var i = 0; i < l.From; i++ )
				for ( var o = 0; o < l.To; o++ )
					l.Weights[Fast.At( i, o / 4, l.From )][o % 4] = MathF.Sqrt( -2f * MathF.Log( 1f - random.NextSingle() * 0.99999f ) ) * MathF.Cos( MathF.PI * 2f * random.NextSingle() ) * scale;
		}
	}

	/// <param name="sizes">Inputs, then each hidden layer, then outputs.</param>
	/// <param name="parameters">For each layer, the weights of each output in turn, then the biases.</param>
	/// <param name="memory">How many numbers it can remember.</param>
	public NeuralNet( int[] sizes, float[] parameters, int memory = 0, int notes = 0 )
	{
		(Sizes, Memory, Notes) = (sizes, memory, notes);
		Layers = Shape( sizes, memory, notes ).Select( s => new Layer( s.From, s.To ) ).ToArray();
		if ( parameters is not null ) SetParameters( parameters );
	}

	/// <summary>
	/// How many numbers go into and out of each layer. To remember anything it needs another layer or two, just before the last, to work
	/// out what. They and the last layer see what's remembered as well as the layer before.
	/// </summary>
	internal static (int From, int To)[] Shape( int[] sizes, int memory, int notes )
	{
		var plain = Enumerable.Range( 0, sizes.Length - 1 ).Select( l => (sizes[l], sizes[l + 1]) ).ToArray();
		if ( memory == 0 && notes == 0 ) return plain;
		if ( plain.Length < 2 || memory % 4 != 0 )
			throw new ArgumentException( "To remember things, a network needs a hidden layer, and its memory has to be a multiple of four" );
		var seen = sizes[^2];
		return [.. plain[..^1], .. memory > 0 ? new[] { (seen + memory, memory * 2) } : [], .. notes > 0 ? new[] { (seen, notes * Notebook.Orders) } : [], (seen + memory + notes * Notebook.Width, sizes[^1])];
	}

	/// <summary>Think, with what somebody remembers, and change that to what they'll remember next time.</summary>
	/// <param name="memory"><see cref="Remembers"/> numbers. Start with zeros, and set them back to zero to forget everything.</param>
	public float[] Think( float[] memory = null )
	{
		if ( Remembers > 0 && memory is null )
			throw new InvalidOperationException( "This network has a memory, so say whose with Think( memory )" );
		only[0] = memory;
		ThinkTogether( 1, only );
		return Output;
	}

	/// <summary>Several characters think at once, each about their own <see cref="InputOf"/>.</summary>
	/// <param name="count">How many, up to <see cref="Seats"/>.</param>
	/// <param name="memories">What each of them remembers. It isn't looked at if the network has no memory.</param>
	public void ThinkTogether( int count, ReadOnlySpan<float[]> memories = default )
	{
		var (last, made, seen) = (Layers.Length - 1, Sizes.Length - 2, Sizes[^2]);
		for ( var l = 0; l < made; l++ ) Run( l, count, true );
		if ( Remembers > 0 )
		{
			for ( var s = 0; s < count; s++ ) Array.Copy( At( s ).Values[made], At( s ).Joined, seen );
			if ( Memory > 0 )
			{
				for ( var s = 0; s < count; s++ ) Array.Copy( memories[s], 0, At( s ).Joined, seen, Memory );
				Run( made, count, false );
				for ( var s = 0; s < count; s++ )
				{
					Update( At( s ).Sums[made], memories[s] );
					Array.Copy( memories[s], 0, At( s ).Joined, seen, Memory );
				}
			}
			if ( Notes > 0 ) Run( last - 1, count, false );
			for ( var s = 0; s < count; s++ )
				for ( var page = 0; page < Notes; page++ )
					Notebook.Use( At( s ).Values[last].AsSpan( page * Notebook.Orders, Notebook.Orders ), memories[s].AsSpan( Memory + page * Notebook.PageSize, Notebook.PageSize ), At( s ).Joined.AsSpan( seen + Memory + page * Notebook.Width, Notebook.Width ) );
		}
		Run( last, count, false );
	}

	/// <summary>Each thing remembered has a gate, from 0 to keep it to 1 to replace it with something new.</summary>
	void Update( Float4[] change, float[] memory )
	{
		for ( var i = 0; i < Memory / 4; i++ )
		{
			var m = memory.AsSpan( i * 4, 4 );
			var was = new Float4( m[0], m[1], m[2], m[3] );
			was += (Fast.Tanh( change[Memory / 4 + i] ) - was) * Fast.Sigmoid( change[i] );
			(m[0], m[1], m[2], m[3]) = (was.X, was.Y, was.Z, was.W);
		}
	}

	/// <summary>Put everybody through one layer, and finish with a tanh if it's to be squashed.</summary>
	void Run( int layer, int count, bool squash )
	{
		// The last layer, and the one that works out what to remember, see what's remembered as well
		var (l, made) = (Layers[layer], Math.Min( layer, Sizes.Length - 2 ));
		var joined = Remembers > 0 && (layer == Layers.Length - 1 || (Memory > 0 && layer == Sizes.Length - 2));
		ReadOnlySpan<float> From( int s ) => (joined ? seats[s].Joined : seats[s].Values[made]).AsSpan( 0, l.From );
		for ( var s = 0; s < count; s++ ) Array.Copy( l.Biases, At( s ).Sums[layer], l.Biases.Length );

		// With three, the fourth seat does somebody's sums again, and nobody looks at them
		if ( count > 2 ) Fast.AddInputs( From( 0 ), From( 1 ), From( 2 ), From( count - 1 ), l.Weights, seats[0].Sums[layer], seats[1].Sums[layer], seats[2].Sums[layer], At( 3 ).Sums[layer] );
		else for ( var s = 0; s < count; s++ ) Fast.AddInputs( From( s ), l.Weights, seats[s].Sums[layer] );

		for ( var s = 0; s < count; s++ )
			for ( var b = 0; b < l.Biases.Length; b++ )
				(squash ? Fast.Tanh( seats[s].Sums[layer][b] ) : seats[s].Sums[layer][b]).CopyTo( seats[s].Values[layer + 1], b * 4 );
	}

	// --- Saving, loading and copying ---

	public float[] GetParameters()
	{
		var parameters = new float[Layers.Sum( l => (l.From + 1) * l.To )];
		Exchange( parameters, false );
		return parameters;
	}

	public void SetParameters( float[] parameters ) => Exchange( parameters, true );

	void Exchange( float[] all, bool take )
	{
		if ( all.Length != Layers.Sum( l => (l.From + 1) * l.To ) )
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
		static float One( ReadOnlySpan<float> rows, int at ) => at < rows.Length ? rows[at] : 0f;
	}

	/// <summary>
	/// Pack the weights into text. Compact enough to keep in code or a save file, because they're 16-bit numbers. A network that's been
	/// through <see cref="TakeUnscaled"/> takes twice as much, because some of its weights can be a great deal bigger than others.
	/// </summary>
	public string Save( out float scale )
	{
		var parameters = GetParameters();
		var step = scale = MathF.Max( 1e-6f, parameters.Max( MathF.Abs ) ) / 32767f;
		if ( unscaled )
		{
			scale = 1f;
			var exact = new byte[parameters.Length * 4];
			Buffer.BlockCopy( parameters, 0, exact, 0, exact.Length );
			return Convert.ToBase64String( exact );
		}
		var numbers = parameters.Select( p => (short)MathF.Round( p / step ) ).ToArray();
		var bytes = new byte[numbers.Length * 2];
		Buffer.BlockCopy( numbers, 0, bytes, 0, bytes.Length );
		return Convert.ToBase64String( bytes );
	}

	public static NeuralNet Load( int[] sizes, float scale, string text, int memory = 0, int notes = 0 )
	{
		var bytes = Convert.FromBase64String( text );
		if ( bytes.Length == Shape( sizes, memory, notes ).Sum( s => (s.From + 1) * s.To ) * 4 )
		{
			var exact = new float[bytes.Length / 4];
			Buffer.BlockCopy( bytes, 0, exact, 0, bytes.Length );
			return new NeuralNet( sizes, exact, memory, notes ) { unscaled = true };
		}
		var numbers = new short[bytes.Length / 2];
		Buffer.BlockCopy( bytes, 0, numbers, 0, bytes.Length );
		return new NeuralNet( sizes, numbers.Select( n => n * scale ).ToArray(), memory, notes );
	}

	/// <summary>
	/// Change a network that was taught with scaled numbers so that it takes them as they are. Each input
	/// was taught as its distance from <paramref name="middle"/>, divided by <paramref name="spread"/>.
	/// </summary>
	public NeuralNet TakeUnscaled( float[] middle, float[] spread )
	{
		var weights = GetParameters();
		int inputs = Sizes[0], outputs = Sizes[1];
		for ( var n = 0; n < outputs * inputs; n++ )
			weights[outputs * inputs + n / inputs] -= (weights[n] /= spread[n % inputs]) * middle[n % inputs];
		SetParameters( weights );
		unscaled = true;
		return this;
	}

	/// <summary>The same for what comes out: the first few answers were taught as distances from the middle, and now they'll be as they really are.</summary>
	public NeuralNet GiveUnscaled( float[] middle, float[] spread )
	{
		var weights = GetParameters();
		var (inputs, outputs) = (Layers[^1].From, Layers[^1].To);
		var start = weights.Length - (inputs + 1) * outputs;
		for ( var o = 0; o < middle.Length; o++ )
		{
			for ( var i = 0; i < inputs; i++ ) weights[start + o * inputs + i] *= spread[o];
			ref var bias = ref weights[start + outputs * inputs + o];
			bias = bias * spread[o] + middle[o];
		}
		SetParameters( weights );
		unscaled = true;
		return this;
	}

	public NeuralNet Copy() => new( Sizes, GetParameters(), Memory, Notes ) { unscaled = unscaled };
}
