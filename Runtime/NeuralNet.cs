using System;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// A neural network that runs fast inside s&amp;box: tanh hidden layers and plain outputs.
/// Put numbers in <see cref="Input"/>, call <see cref="Think"/>, and read <see cref="Output"/>.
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

	/// <summary>How many numbers it remembers between thoughts. 0 if it only ever thinks about now.</summary>
	public int Memory { get; }

	/// <summary>Write what the network should look at here.</summary>
	public float[] Input => Values[0];

	/// <summary>The latest answer. Can be a few numbers longer than the last size, so don't rely on its Length.</summary>
	public float[] Output => Values[^1];

	// Weights are stored four outputs at a time: Weights[layer][input * blocks + block]
	internal readonly Float4[][] Weights;
	internal readonly Float4[][] Biases;
	internal readonly Float4[][] Sums;
	internal readonly float[][] Values;

	/// <summary>What the last layer was working from in the latest thought: what it made of what it saw, then what it remembers.</summary>
	public ReadOnlySpan<float> OnItsMind => Memory > 0 ? joined : Values[^2].AsSpan( 0, from[^1] );

	// With memory there's one more layer, just before the last, which works out what to remember. It and the
	// last layer see what's remembered as well as the layer before
	readonly int[] from, to;
	readonly float[] joined;

	internal int Layers => from.Length;
	internal static int Blocks( int outputs ) => (outputs + 3) / 4;

	/// <summary>A network that knows nothing yet, with random weights.</summary>
	public NeuralNet( int[] sizes, int seed, int memory = 0 )
		: this( sizes, memory, empty: true )
	{
		var random = new Random( seed );
		for ( var layer = 0; layer < Layers; layer++ )
		{
			// Start the last layer small, so a fresh network has no strong opinions
			var scale = (layer == Layers - 1 ? 0.1f : 1f) / MathF.Sqrt( from[layer] );
			var blocks = Blocks( to[layer] );
			for ( var i = 0; i < from[layer]; i++ )
				for ( var o = 0; o < to[layer]; o++ )
					Weights[layer][i * blocks + o / 4][o % 4] = Bell( random ) * scale;
		}
	}

	/// <param name="sizes">Inputs, then each hidden layer, then outputs.</param>
	/// <param name="parameters">For each layer, the weights of each output in turn, then the biases.</param>
	/// <param name="memory">How many numbers it can remember.</param>
	public NeuralNet( int[] sizes, float[] parameters, int memory = 0 )
		: this( sizes, memory, empty: true )
	{
		SetParameters( parameters );
	}

	NeuralNet( int[] sizes, int memory, bool empty )
	{
		Sizes = sizes;
		Memory = memory;
		(from, to) = Shape( sizes, memory );
		joined = memory > 0 ? new float[sizes[^2] + memory] : null;
		Weights = new Float4[Layers][];
		Biases = new Float4[Layers][];
		Sums = new Float4[Layers][];
		Values = new float[Layers + 1][];
		Values[0] = new float[sizes[0]];

		for ( var layer = 0; layer < Layers; layer++ )
		{
			var blocks = Blocks( to[layer] );
			Weights[layer] = new Float4[from[layer] * blocks];
			Biases[layer] = new Float4[blocks];
			Sums[layer] = new Float4[blocks];
			Values[layer + 1] = new float[blocks * 4];
		}
	}

	/// <summary>How many numbers go into and out of each layer.</summary>
	internal static (int[] From, int[] To) Shape( int[] sizes, int memory )
	{
		var layers = sizes.Length - 1;
		if ( memory == 0 )
			return (sizes[..layers], sizes[1..]);
		if ( layers < 2 )
			throw new ArgumentException( "A network needs a hidden layer to have a memory" );
		int[] from = [.. sizes[..(layers - 1)], sizes[^2] + memory, sizes[^2] + memory], to = [.. sizes[1..layers], memory * 2, sizes[^1]];
		return (from, to);
	}

	static float Bell( Random random )
		=> MathF.Sqrt( -2f * MathF.Log( 1f - random.NextSingle() * 0.99999f ) ) * MathF.Cos( MathF.PI * 2f * random.NextSingle() );

	public float[] Think()
	{
		if ( Memory > 0 )
			throw new InvalidOperationException( "This network has a memory, so say whose with Think( memory )" );
		for ( var layer = 0; layer < Layers; layer++ )
			Run( layer, Values[layer].AsSpan( 0, from[layer] ), layer < Layers - 1 );
		return Output;
	}

	/// <summary>Think, with what somebody remembers, and change that to what they'll remember next time.</summary>
	/// <param name="memory"><see cref="Memory"/> numbers. Start with zeros, and set them back to zero to forget everything.</param>
	public float[] Think( float[] memory )
	{
		if ( Memory == 0 )
			return Think();

		var before = Layers - 2;
		for ( var layer = 0; layer < before; layer++ )
			Run( layer, Values[layer].AsSpan( 0, from[layer] ), true );

		var seen = Sizes[^2];
		Array.Copy( Values[before], joined, seen );
		Array.Copy( memory, 0, joined, seen, Memory );
		Run( before, joined, false );

		// Each thing remembered has a gate, from 0 to keep it to 1 to replace it with something new
		var change = Values[before + 1];
		for ( var i = 0; i < Memory; i++ )
			memory[i] += (MathF.Tanh( change[Memory + i] ) - memory[i]) / (1f + MathF.Exp( -change[i] ));

		Array.Copy( memory, 0, joined, seen, Memory );
		Run( before + 1, joined, false );
		return Output;
	}

	void Run( int layer, ReadOnlySpan<float> input, bool squash )
	{
		var sum = Sums[layer].AsSpan();
		Biases[layer].AsSpan().CopyTo( sum );
		AddInputs( input, Weights[layer], sum );
		var output = Values[layer + 1];
		for ( var block = 0; block < sum.Length; block++ )
			(squash ? Tanh( sum[block] ) : sum[block]).CopyTo( output, block * 4 );
	}

	/// <summary>Add input times weight to every output, taking inputs four at a time and skipping those that are zero.</summary>
	static void AddInputs( ReadOnlySpan<float> input, ReadOnlySpan<Float4> weight, Span<Float4> sum )
	{
		var blocks = sum.Length;
		Span<int> found = stackalloc int[4];
		var count = 0;

		for ( var i = 0; i < input.Length; i++ )
		{
			if ( input[i] == 0f )
				continue;

			found[count++] = i;
			if ( count < 4 )
				continue;

			count = 0;
			var w0 = weight.Slice( found[0] * blocks, blocks );
			var w1 = weight.Slice( found[1] * blocks, blocks );
			var w2 = weight.Slice( found[2] * blocks, blocks );
			var w3 = weight.Slice( found[3] * blocks, blocks );
			var x0 = new Float4( input[found[0]] );
			var x1 = new Float4( input[found[1]] );
			var x2 = new Float4( input[found[2]] );
			var x3 = new Float4( input[found[3]] );

			for ( var b = 0; b < sum.Length; b++ )
			{
				var s = Float4.FusedMultiplyAdd( w0[b], x0, sum[b] );
				s = Float4.FusedMultiplyAdd( w1[b], x1, s );
				s = Float4.FusedMultiplyAdd( w2[b], x2, s );
				sum[b] = Float4.FusedMultiplyAdd( w3[b], x3, s );
			}
		}

		for ( var f = 0; f < count; f++ )
		{
			var w = weight.Slice( found[f] * blocks, blocks );
			var x = new Float4( input[found[f]] );
			for ( var b = 0; b < sum.Length; b++ )
				sum[b] = Float4.FusedMultiplyAdd( w[b], x, sum[b] );
		}
	}

	static Float4 Tanh( Float4 x )
	{
		// A ratio of two polynomials, good to a few parts in ten million. Past 7.9 the answer is 1
		x = Float4.Clamp( x, new Float4( -7.9053111f ), new Float4( 7.9053111f ) );
		var s = x * x;
		var top = Float4.FusedMultiplyAdd( s, new Float4( -2.76076847742355e-16f ), new Float4( 2.00018790482477e-13f ) );
		top = Float4.FusedMultiplyAdd( top, s, new Float4( -8.60467152213735e-11f ) );
		top = Float4.FusedMultiplyAdd( top, s, new Float4( 5.12229709037114e-08f ) );
		top = Float4.FusedMultiplyAdd( top, s, new Float4( 1.48572235717979e-05f ) );
		top = Float4.FusedMultiplyAdd( top, s, new Float4( 6.37261928875436e-04f ) );
		top = Float4.FusedMultiplyAdd( top, s, new Float4( 4.89352455891786e-03f ) );
		var bottom = Float4.FusedMultiplyAdd( s, new Float4( 1.19825839466702e-06f ), new Float4( 1.18534705686654e-04f ) );
		bottom = Float4.FusedMultiplyAdd( bottom, s, new Float4( 2.26843463243900e-03f ) );
		bottom = Float4.FusedMultiplyAdd( bottom, s, new Float4( 4.89352518554385e-03f ) );
		return x * top / bottom;
	}

	// --- Saving, loading and copying ---

	public float[] GetParameters()
	{
		var count = 0;
		for ( var layer = 0; layer < Layers; layer++ )
			count += (from[layer] + 1) * to[layer];

		var parameters = new float[count];
		var write = 0;
		for ( var layer = 0; layer < Layers; layer++ )
		{
			var blocks = Blocks( to[layer] );
			for ( var o = 0; o < to[layer]; o++ )
				for ( var i = 0; i < from[layer]; i++ )
					parameters[write++] = Weights[layer][i * blocks + o / 4][o % 4];

			for ( var o = 0; o < to[layer]; o++ )
				parameters[write++] = Biases[layer][o / 4][o % 4];
		}

		return parameters;
	}

	public void SetParameters( float[] parameters )
	{
		var read = 0;
		for ( var layer = 0; layer < Layers; layer++ )
		{
			int inputs = from[layer], outputs = to[layer], blocks = Blocks( outputs );
			if ( read + (inputs + 1) * outputs > parameters.Length )
				throw new ArgumentException( "Too few weights for a network of this size" );

			for ( var o = 0; o < outputs; o++ )
				for ( var i = 0; i < inputs; i++ )
					Weights[layer][i * blocks + o / 4][o % 4] = parameters[read++];

			for ( var o = 0; o < outputs; o++ )
				Biases[layer][o / 4][o % 4] = parameters[read++];
		}

		if ( read != parameters.Length )
			throw new ArgumentException( "Too many weights for a network of this size" );
	}

	/// <summary>Pack the weights into text, as 16-bit numbers. Compact enough to keep in code or a save file.</summary>
	public string Save( out float scale )
	{
		var parameters = GetParameters();
		var largest = 1e-6f;
		foreach ( var p in parameters )
			largest = MathF.Max( largest, MathF.Abs( p ) );

		scale = largest / 32767f;
		var bytes = new byte[parameters.Length * 2];
		for ( var i = 0; i < parameters.Length; i++ )
		{
			var number = (short)MathF.Round( parameters[i] / scale );
			bytes[i * 2] = (byte)number;
			bytes[i * 2 + 1] = (byte)(number >> 8);
		}

		return Convert.ToBase64String( bytes );
	}

	public static NeuralNet Load( int[] sizes, float scale, string text, int memory = 0 )
	{
		var bytes = Convert.FromBase64String( text );
		var parameters = new float[bytes.Length / 2];
		for ( var i = 0; i < parameters.Length; i++ )
			parameters[i] = (short)(bytes[i * 2] | (bytes[i * 2 + 1] << 8)) * scale;

		return new NeuralNet( sizes, parameters, memory );
	}

	/// <summary>
	/// Change a network that was taught with scaled numbers so that it takes them as they are. Each input
	/// was taught as its distance from <paramref name="middle"/>, divided by <paramref name="spread"/>.
	/// </summary>
	public NeuralNet TakeUnscaled( float[] middle, float[] spread )
	{
		var weights = GetParameters();
		int inputs = Sizes[0], outputs = Sizes[1];
		for ( var o = 0; o < outputs; o++ )
		{
			for ( var i = 0; i < inputs; i++ )
			{
				var weight = weights[o * inputs + i] /= spread[i];
				weights[outputs * inputs + o] -= weight * middle[i];
			}
		}
		SetParameters( weights );
		return this;
	}

	public NeuralNet Copy() => new( Sizes, GetParameters(), Memory );
}
