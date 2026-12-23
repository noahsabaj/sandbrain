using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.Intrinsics;

namespace Sandbrain;

/// <summary>
/// A tanh network with hand-written gradients, run on many samples at once. They can be steps in time for several players, in which
/// case it can remember things from one to the next, just as <see cref="NeuralNet"/> does.
/// All weights live in one array, laid out as NeuralNet expects: each layer's weights by output, then its biases.
/// </summary>
public sealed unsafe class Network
{
	const int Width = Notebook.Width, PageSize = Notebook.PageSize;

	public readonly int[] Sizes;
	public readonly float[] Parameters;

	/// <summary>How many numbers it remembers from one step to the next, how many pages of notes, and how much that is altogether.</summary>
	public readonly int Memory, Notes;
	public int Remembers => Memory + Notes * PageSize;

	/// <summary>How much the last layer works from: what they made of what they saw, and what they remember.</summary>
	public int Mind => Layers[^1].From;

	internal readonly record struct Layer( int From, int To, int Weights )
	{
		public int Biases => Weights + From * To;
	}
	internal readonly Layer[] Layers;

	// The layers that work out what to remember, if there are any
	Layer Gates => Layers[Sizes.Length - 2];
	Layer Orders => Layers[^2];

	// The same weights by input instead of by output, which the forward pass wants if there's no special hardware
	readonly float[] turned, mean, square;
	int step;

	/// <summary>How many steps the longest memories last to begin with.</summary>
	const float Longest = 1024f;

	public Network( int[] sizes, ref Rng rng, float lastScale, int memory = 0, int notes = 0 )
	{
		(Sizes, Memory, Notes) = (sizes, memory, notes);
		var count = 0;
		Layers = NeuralNet.Shape( sizes, memory, notes ).Select( s => new Layer( s.From, s.To, (count += (s.From + 1) * s.To) - (s.From + 1) * s.To ) ).ToArray();
		(Parameters, turned, mean, square) = (new float[count], new float[count], new float[count], new float[count]);
		foreach ( var l in Layers )
			for ( var i = 0; i < l.From * l.To; i++ )
				Parameters[l.Weights + i] = MathF.Sqrt( -2f * MathF.Log( 1f - rng.Float() * 0.999999f ) ) * MathF.Cos( MathF.PI * 2f * rng.Float() ) * (l == Layers[^1] ? lastScale : 1f) / MathF.Sqrt( l.From );

		// Some memories start out fleeting, and others last for a thousand steps. If they all faded quickly to begin with,
		// nothing from long ago would be left to learn from
		for ( var i = 0; i < memory; i++ )
			Parameters[Gates.Biases + i] = -MathF.Log( MathF.Pow( Longest, rng.Float() ) );
		for ( var page = 0; page < notes; page++ )
		{
			// The same for pages of notes, from a page that fades in four steps to one that lasts. They start out writing lightly
			var kept = MathF.Pow( 0.5f, 1f / (4f * MathF.Pow( Longest / 4f, notes == 1 ? 1f : page / (notes - 1f) )) );
			var first = page * Notebook.Orders + Width * 3;
			(Parameters[Orders.Biases + first], Parameters[Orders.Biases + first + 1]) = (-1.5f, MathF.Log( kept / (1f - kept) ));
			foreach ( ref var weight in Parameters.AsSpan( Orders.Weights + first * Orders.From, Orders.From * 2 ) ) weight *= 0.1f;
		}
		Changed();
	}

	/// <summary>Call after changing Parameters.</summary>
	public void Changed()
	{
		if ( Matrix.HasHardware ) return;
		foreach ( var l in Layers )
			for ( var o = 0; o < l.To; o++ )
				for ( var i = 0; i < l.From; i++ )
					turned[l.Weights + i * l.To + o] = Parameters[l.Weights + o * l.From + i];
	}

	/// <summary>Per-thread working space for up to <c>Capacity</c> samples.</summary>
	public sealed class Tape
	{
		public readonly int Capacity;
		public readonly float[][] Values, Errors;
		public readonly float[] Gradient;

		/// <summary>What the last layer works from, which is what's on their mind.</summary>
		public readonly float[] After, AfterError;

		/// <summary>How that should have been different for some other reason, such as to predict better. Added in by Backward, and then cleared.</summary>
		public readonly float[] AlsoWrong;

		// Everything remembered before and after each step, and what came out of the layers that work out what to remember
		public readonly float[] Before, BeforeError, Remembered, RememberedError, Change, ChangeError, Asked, AskedError;
		public readonly (float Look, float Key)[] Scales;

		/// <param name="input">Something to work from, if it's already somewhere else.</param>
		public Tape( Network n, int capacity, float[] input = null )
		{
			float[] Room( int each ) => new float[each * capacity];
			Capacity = capacity;
			(Values, Errors) = (Array.ConvertAll( n.Sizes, Room ), Array.ConvertAll( n.Sizes, Room ));
			if ( input is not null ) Values[0] = input;
			Gradient = new float[n.Parameters.Length];
			AlsoWrong = Room( n.Mind );
			(After, AfterError) = n.Remembers > 0 ? (Room( n.Mind ), Room( n.Mind )) : (Values[^2], Errors[^2]);
			(Before, BeforeError, Remembered, RememberedError) = (Room( n.Remembers ), Room( n.Remembers ), Room( n.Remembers ), Room( n.Remembers ));
			(Change, ChangeError) = (Room( n.Memory * 2 ), Room( n.Memory * 2 ));
			(Asked, AskedError, Scales) = (Room( n.Notes * Notebook.Orders ), Room( n.Notes * Notebook.Orders ), new (float, float)[n.Notes * capacity]);
		}
		public float[] Input => Values[0];
		public float[] Output => Values[^1];
		public float[] OutputError => Errors[^1];
	}

	/// <summary>
	/// Run the samples in the tape's Input. With a memory they're in order of time: every player's first step, then every player's second.
	/// </summary>
	/// <param name="start">What each player remembers at the start, if they remember anything.</param>
	/// <param name="fresh">For each sample, whether it's the start of a new round, with nothing remembered.</param>
	public float[] Forward( Tape t, int players, int steps = 1, float[] start = null, bool[] fresh = null )
	{
		var count = players * steps;
		for ( var l = 0; l < Sizes.Length - 2; l++ )
		{
			Across( Layers[l], t.Values[l], 0, Sizes[l], t.Values[l + 1], 0, count );
			Rows.Change<Squash>( t.Values[l + 1].AsSpan( 0, count * Sizes[l + 1] ) );
		}
		if ( Remembers > 0 ) Remember( t, players, steps, start, fresh );
		Across( Layers[^1], t.After, 0, Mind, t.Output, 0, count );
		return t.Output;
	}

	void Remember( Tape t, int players, int steps, float[] start, bool[] fresh )
	{
		int seen = Sizes[^2], both = seen + Memory, all = Remembers;
		var hidden = t.Values[^2];

		// What they see can be dealt with for every step at once, and only what they remember has to wait for the step before
		if ( Memory > 0 ) Across( Gates, hidden, 0, seen, t.Change, 0, players * steps, 0, seen );
		if ( Notes > 0 ) Across( Orders, hidden, 0, seen, t.Asked, 0, players * steps );
		for ( var first = 0; first < players * steps; first += players )
		{
			for ( var n = first; n < first + players; n++ )
				if ( fresh[n] ) Array.Clear( t.Before, n * all, all );
				else if ( first == 0 ) Array.Copy( start, n * all, t.Before, n * all, all );
				else Array.Copy( t.Remembered, (n - players) * all, t.Before, n * all, all );
			if ( Memory > 0 ) Across( Gates, t.Before, first * all, all, t.Change, first * Memory * 2, players, seen, Memory );
			for ( var n = first; n < first + players; n++ )
			{
				Span<float> was = t.Before.AsSpan( n * all, all ), now = t.Remembered.AsSpan( n * all, all ), after = t.After.AsSpan( n * Mind, Mind );
				hidden.AsSpan( n * seen, seen ).CopyTo( after );
				if ( Memory > 0 )
				{
					Span<float> gate = Gated( t.Change, n ), fresher = Fresh( t.Change, n );
					Rows.Change<Gate>( gate );
					Rows.Change<Squash>( fresher );
					gate.CopyTo( now );
					Rows.Change<Between>( now[..Memory], was[..Memory], fresher );
					now[..Memory].CopyTo( after[seen..] );
				}
				was[Memory..].CopyTo( now[Memory..] );
				for ( var page = 0; page < Notes; page++ )
					t.Scales[n * Notes + page] = Notebook.Use( Order( t.Asked, n, page ), Page( now, page ), after.Slice( both + page * Width, Width ) );
			}
		}
	}

	Span<float> Gated( float[] change, int n ) => change.AsSpan( n * Memory * 2, Memory );
	Span<float> Fresh( float[] change, int n ) => change.AsSpan( n * Memory * 2 + Memory, Memory );
	Span<float> Order( float[] asked, int n, int page ) => asked.AsSpan( (n * Notes + page) * Notebook.Orders, Notebook.Orders );
	Span<float> Page( Span<float> remembered, int page ) => remembered.Slice( Memory + page * PageSize, PageSize );

	/// <summary>Add these samples' gradients, given the errors already written to OutputError.</summary>
	/// <param name="toInputs">Also work out how the inputs should have been different, in Errors[0].</param>
	public void Backward( Tape t, int players, int steps = 1, bool[] fresh = null, bool toInputs = false )
	{
		var count = players * steps;
		Gather( Layers[^1], t.After, Mind, t.OutputError, t, count );
		Back( Layers[^1], t.OutputError, 0, t.AfterError, 0, Mind, count );
		Rows.Change<AddScaled>( t.AfterError.AsSpan( 0, count * Mind ), t.AlsoWrong );
		Array.Clear( t.AlsoWrong );
		if ( Remembers > 0 ) Recall( t, players, steps, fresh );
		for ( var l = Sizes.Length - 3; l >= 0; l-- )
		{
			Rows.Change<Slope>( t.Errors[l + 1].AsSpan( 0, count * Sizes[l + 1] ), t.Values[l + 1] );
			Gather( Layers[l], t.Values[l], Sizes[l], t.Errors[l + 1], t, count );
			if ( l > 0 || toInputs ) Back( Layers[l], t.Errors[l + 1], 0, t.Errors[l], 0, Sizes[l], count );
		}
	}

	/// <summary>Work back from the last step to the first, to see how what was remembered should have been different, and so what was made of what they saw.</summary>
	void Recall( Tape t, int players, int steps, bool[] fresh )
	{
		int count = players * steps, seen = Sizes[^2], both = seen + Memory, all = Remembers;
		Array.Clear( t.RememberedError, 0, count * all );
		for ( var n = 0; n < count; n++ ) Array.Copy( t.AfterError, n * Mind + seen, t.RememberedError, n * all, Memory );
		Span<float> unused = stackalloc float[all];
		for ( var first = count - players; first >= 0; first -= players )
		{
			for ( var n = first; n < first + players && Memory > 0; n++ )
			{
				var error = t.RememberedError.AsSpan( n * all, Memory );
				error.CopyTo( Gated( t.ChangeError, n ) );
				error.CopyTo( Fresh( t.ChangeError, n ) );
				Rows.Change<GateSlope>( Gated( t.ChangeError, n ), Gated( t.Change, n ), Fresh( t.Change, n ), t.Before.AsSpan( n * all, Memory ) );
				Rows.Change<FreshSlope>( Fresh( t.ChangeError, n ), Gated( t.Change, n ), Fresh( t.Change, n ) );
			}
			if ( Memory > 0 ) Back( Gates, t.ChangeError, first * Memory * 2, t.BeforeError, first * all, all, players, seen, Memory );
			for ( var n = first; n < first + players; n++ )
			{
				Span<float> error = t.RememberedError.AsSpan( n * all, all ), before = first == 0 || fresh[n] ? unused : t.RememberedError.AsSpan( (n - players) * all, all );
				if ( Memory > 0 ) Rows.Change<AddKept>( before[..Memory], t.BeforeError.AsSpan( n * all, Memory ), error[..Memory], Gated( t.Change, n ) );
				for ( var page = 0; page < Notes; page++ )
					Unuse( t.Scales[n * Notes + page], Order( t.Asked, n, page ), Page( t.Before.AsSpan( n * all, all ), page ), Page( t.Remembered.AsSpan( n * all, all ), page ),
						t.AfterError.AsSpan( n * Mind + both + page * Width, Width ), Page( error, page ), Order( t.AskedError, n, page ), Page( before, page ) );
			}
		}

		var hidden = t.Errors[^2];
		for ( var n = 0; n < count; n++ ) Array.Copy( t.AfterError, n * Mind, hidden, n * seen, seen );
		if ( Memory > 0 )
		{
			Gather( Gates, t.Values[^2], seen, t.ChangeError, t, count, 0, seen );
			Gather( Gates, t.Before, all, t.ChangeError, t, count, seen, Memory );
			Back( Gates, t.ChangeError, 0, hidden, 0, seen, count, 0, seen, add: true );
		}
		if ( Notes == 0 ) return;
		Gather( Orders, t.Values[^2], seen, t.AskedError, t, count );
		Back( Orders, t.AskedError, 0, hidden, 0, seen, count, add: true );
	}

	/// <summary>
	/// Work back through <see cref="Notebook.Use"/>: how its orders, and what was on the page before, should have been different.
	/// </summary>
	/// <param name="orders">What the orders came to.</param>
	/// <param name="was">The page before.</param>
	/// <param name="now">The page after.</param>
	/// <param name="foundError">How wrong what was looked up was.</param>
	/// <param name="pageError">How wrong the page left behind was, for the sake of everything later.</param>
	static void Unuse( (float Look, float Key) scales, ReadOnlySpan<float> orders, ReadOnlySpan<float> was, ReadOnlySpan<float> now, ReadOnlySpan<float> foundError, Span<float> pageError, Span<float> ordersError, Span<float> before )
	{
		ReadOnlySpan<float> look = orders[..Width], key = orders.Slice( Width, Width ), note = orders.Slice( Width * 2, Width );
		Span<float> lookError = ordersError[..Width], keyError = ordersError.Slice( Width, Width );
		var (firmly, kept, firmlyError, keptError) = (orders[Width * 3], orders[Width * 3 + 1], 0f, 0f);
		ordersError.Clear();
		for ( var row = 0; row < Width; row++ )
		{
			ReadOnlySpan<float> page = was.Slice( row * Width, Width );
			var wrong = pageError.Slice( row * Width, Width );

			// It was read from after it was written on
			Rows.Change<AddScaled>( wrong, look, by: foundError[row] );
			Rows.Change<AddScaled>( lookError, now.Slice( row * Width, Width ), by: foundError[row] );

			var there = Rows.Dot( page, key );
			var miss = note[row] - kept * there;
			var changeError = Rows.Dot( wrong, key );
			Rows.Change<AddScaled>( keyError, wrong, by: firmly * miss );
			Rows.Change<AddScaled>( keyError, page, by: -changeError * firmly * kept );
			firmlyError += changeError * miss;
			keptError += Rows.Dot( wrong, page ) - changeError * firmly * there;
			ordersError[Width * 2 + row] = changeError * firmly * (1f - note[row] * note[row]);
			Rows.Change<AddScaled>( before.Slice( row * Width, Width ), wrong, by: kept );
			Rows.Change<AddScaled>( before.Slice( row * Width, Width ), key, by: -changeError * firmly * kept );
		}

		// They're all scaled to the same length, so only a change of direction matters
		void Turn( ReadOnlySpan<float> x, Span<float> error, float scale )
		{
			var along = Rows.Dot( x, error );
			for ( var i = 0; i < Width; i++ ) error[i] = (error[i] - x[i] * along) * scale;
		}
		Turn( look, lookError, scales.Look );
		Turn( key, keyError, scales.Key );
		ordersError[Width * 3] = firmlyError * firmly * (1f - firmly);
		ordersError[Width * 3 + 1] = keptError * kept * (1f - kept);
	}

	/// <summary>Put some samples through a layer, without squashing the result.</summary>
	/// <param name="xStride">How far it is from one sample's inputs to the next's.</param>
	/// <param name="first">Which of the layer's inputs these are, if it isn't all of them. The biases go in with the first.</param>
	/// <param name="some">How many of its inputs these are.</param>
	void Across( Layer l, float[] x, int xStart, int xStride, float[] y, int yStart, int count, int first = 0, int some = 0 )
	{
		if ( first == 0 )
			for ( var n = 0; n < count; n++ ) Array.Copy( Parameters, l.Biases, y, yStart + n * l.To, l.To );
		fixed ( float* from = &x[xStart], to = &y[yStart], w = &Parameters[l.Weights + first], sideways = &turned[l.Weights + first * l.To] )
			Matrix.MultiplyAdd( count, l.To, some > 0 ? some : l.From, from, xStride, false, Matrix.HasHardware ? w : sideways, Matrix.HasHardware ? l.From : l.To, Matrix.HasHardware, to, l.To );
	}

	/// <summary>Add up the gradient of a layer's weights, given what went in and how wrong what came out was.</summary>
	void Gather( Layer l, float[] x, int xStride, float[] error, Tape t, int count, int first = 0, int some = 0 )
	{
		fixed ( float* from = x, wrong = error, g = &t.Gradient[l.Weights + first] )
			Matrix.MultiplyAdd( l.To, some > 0 ? some : l.From, count, wrong, l.To, true, from, xStride, false, g, l.From );
		for ( var n = 0; n < count && first == 0; n++ )
			Rows.Change<AddScaled>( t.Gradient.AsSpan( l.Biases, l.To ), error.AsSpan( n * l.To, l.To ) );
	}

	/// <summary>Work out how wrong a layer's inputs were from how wrong its outputs were.</summary>
	void Back( Layer l, float[] error, int errorStart, float[] xError, int xStart, int xStride, int count, int first = 0, int some = 0, bool add = false )
	{
		if ( some == 0 ) some = l.From;
		if ( !add )
			for ( var n = 0; n < count; n++ ) Array.Clear( xError, xStart + n * xStride, some );
		fixed ( float* wrong = &error[errorStart], to = &xError[xStart], w = &Parameters[l.Weights + first] )
			Matrix.MultiplyAdd( count, some, l.To, wrong, l.To, false, w, l.From, false, to, xStride );
	}

	// --- Learning. Each worker handles one slice of the weights, so the slices can be done side by side ---

	const int SliceSize = 4096;
	public int Slices => (Parameters.Length + SliceSize - 1) / SliceSize;
	(int From, int Length) Slice( int slice ) => (slice * SliceSize, Math.Min( SliceSize, Parameters.Length - slice * SliceSize ));

	/// <summary>Add every tape's gradient into the first, clearing the others. Returns its squared length.</summary>
	public double SumSlice( Tape[] tapes, int slice )
	{
		var (from, length) = Slice( slice );
		var sum = tapes[0].Gradient.AsSpan( from, length );
		foreach ( var t in tapes.Skip( 1 ) )
		{
			Rows.Change<AddScaled>( sum, t.Gradient.AsSpan( from, length ) );
			Array.Clear( t.Gradient, from, length );
		}
		return Rows.Dot( sum, sum );
	}

	public void BeginStep() => step++;

	/// <summary>One step of Adam, with the gradient limited to a length, after <see cref="SumSlice"/> and <see cref="BeginStep"/>.</summary>
	/// <param name="squaredLength">What every slice's length came to.</param>
	public void StepSlice( Tape[] tapes, int slice, float rate, double squaredLength, float maxLength )
	{
		var (from, length) = Slice( slice );
		var clip = (float)Math.Min( 1.0, maxLength / (Math.Sqrt( squaredLength ) + 1e-8) );
		var c1 = rate / (1f - MathF.Pow( 0.9f, step ));
		var c2 = 1f / (1f - MathF.Pow( 0.999f, step ));
		Span<float> p = Parameters.AsSpan( from, length ), m = mean.AsSpan( from, length ), v = square.AsSpan( from, length ), g = tapes[0].Gradient.AsSpan( from, length );
		Rows.Change<Fade9>( m, g, by: clip );
		Rows.Change<Fade999>( v, g, by: clip );
		var i = 0;
		for ( ; i + 4 <= length; i += 4 )
			(Vector128.Create( (ReadOnlySpan<float>)p.Slice( i, 4 ) ) - Vector128.Create( (ReadOnlySpan<float>)m.Slice( i, 4 ) ) * c1 / (Vector128.Sqrt( Vector128.Create( (ReadOnlySpan<float>)v.Slice( i, 4 ) ) * c2 ) + Vector128.Create( 1e-5f ))).CopyTo( p.Slice( i, 4 ) );
		for ( ; i < length; i++ ) p[i] -= c1 * m[i] / (MathF.Sqrt( v[i] * c2 ) + 1e-5f);
		g.Clear();
	}

	/// <summary>Save or load everything it takes to carry on training.</summary>
	internal void Pass( Parcel p )
	{
		var size = Parameters.Length;
		p.Pass( ref size );
		if ( size != Parameters.Length ) throw new ArgumentException( $"That was saved from a network with {size} weights, and this one has {Parameters.Length}" );
		foreach ( var all in new[] { Parameters, mean, square } ) p.Pass( all, all.Length * 4 );
		p.Pass( ref step );
		Changed();
	}
}
