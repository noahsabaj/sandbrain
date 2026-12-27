using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using V = System.Numerics.Vector<float>;

namespace Sandbrain;

/// <summary>
/// A network that's being taught: it does what its <see cref="Plan"/> says for many samples at once, and then goes back through it the other
/// way, to see how every weight should have been different. The samples can be steps in time for several players, so that they can remember
/// things from one to the next, just as a <see cref="Thinker"/> does.
/// All weights live in one array, laid out as NeuralNet expects: each layer's weights by output, then its biases.
/// </summary>
public sealed unsafe class Network
{
	public readonly Plan Plan;
	public readonly float[] Parameters;

	readonly record struct Layer( int From, int To, int Weights )
	{
		public int Biases => Weights + From * To;
	}
	readonly Layer[] layers;
	readonly float[] mean, square;
	readonly int[] count = [0];

	/// <summary>
	/// Where the weights from some of a layer's inputs are laid out twice more, for working forwards and for working back, if there's no
	/// special hardware for it. It's all of its inputs, unless some of them have to wait for what's remembered.
	/// </summary>
	readonly record struct Strip( int Layer, int First, int Some, int Across, int Back );
	readonly Strip[] strips;
	readonly Matrix.Aligned packed;

	/// <summary>What there is to do for every moment at once, what goes a moment at a time, and what comes after that. Each layer with where its weights are laid out.</summary>
	readonly (Plan.Step Do, Strip Strip)[][] steps;
	readonly (Block Was, Block Now)[] kept;
	readonly int[] rows;
	readonly int remembers, recalled;

	/// <param name="net">What it knows to begin with.</param>
	public Network( NeuralNet net )
	{
		var plan = net.Plan;
		(Plan, kept, rows, remembers, recalled) = (plan, plan.Kept, plan.Rows, plan.Remembers, plan.Recalled);
		var total = plan.Start( plan.Layers.Length );
		layers = plan.Layers.Select( ( s, n ) => new Layer( s.From, s.To, plan.Start( n ) ) ).ToArray();
		(Parameters, mean, square) = (net.GetParameters(), new float[total], new float[total]);

		var (room, all) = (0, new Dictionary<(int, int, int), Strip>());
		steps = plan.Steps.Select( part => part.Select( s =>
		{
			if ( s.Op != Op.Layer ) return (s, default);
			if ( !all.TryGetValue( (s.Number, s.First, s.A.Length), out var strip ) )
			{
				strip = all[(s.Number, s.First, s.A.Length)] = new( s.Number, s.First, s.A.Length, room, room + Matrix.Room( s.A.Length, s.To.Length ) );
				room = strip.Back + Matrix.Room( s.To.Length, s.A.Length );
			}
			return (s, strip);
		} ).ToArray() ).ToArray();
		(strips, packed) = (all.Values.ToArray(), Matrix.HasHardware ? null : new Matrix.Aligned( room ));
		Changed();
	}

	/// <summary>Call after changing Parameters. Or do each of the packs, side by side.</summary>
	public void Changed()
	{
		for ( var n = 0; n < Packs; n++ ) Pack( n );
	}

	public int Packs => packed is null ? 0 : strips.Length * 2;
	public void Pack( int n )
	{
		var s = strips[n / 2];
		var l = layers[s.Layer];
		fixed ( float* w = &Parameters[l.Weights + s.First] )
			if ( n % 2 == 0 ) Matrix.Pack( w, s.Some, l.To, 1, l.From, packed.Start + s.Across );
			else Matrix.Pack( w, l.To, s.Some, l.From, 1, packed.Start + s.Back );
	}

	/// <summary>Per-thread working space for up to <c>Capacity</c> samples: everything the plan comes to, and how wrong each of it was.</summary>
	public sealed class Tape
	{
		public readonly int Capacity;
		public readonly float[] Gradient;
		public bool HasGradient;
		internal readonly float[][] Values, Errors;
		internal readonly Matrix.Aligned Strip;
		readonly Network net;

		/// <param name="input">Something to work from, if it's already somewhere else.</param>
		public Tape( Network n, int capacity, float[] input = null )
		{
			float[] Room( int each ) => new float[each * capacity];
			(net, Capacity, Gradient) = (n, capacity, new float[n.Parameters.Length]);
			(Values, Errors) = (Array.ConvertAll( n.rows, Room ), Array.ConvertAll( n.rows, Room ));
			if ( input is not null ) Values[0] = input;
			Strip = n.packed is null ? null : new( Matrix.Room( Deep, n.strips.Max( s => s.Some ) ) );
		}
		public float[] Input => Values[0];
		public float[] Mind => Values[net.Plan.Mind.Of];
		public float[] Output => Values[net.Plan.Out.Of];
		public float[] OutputError => Errors[net.Plan.Out.Of];

		/// <summary>Everything somebody remembers after one of the samples.</summary>
		public void Remembered( int sample, Span<float> to )
		{
			foreach ( var (was, now) in net.kept ) Of( Values, now, sample ).CopyTo( to.Slice( was.At, was.Length ) );
		}
		internal Span<float> Of( float[][] all, Block x, int n ) => all[x.Of].AsSpan( n * net.rows[x.Of] + x.At, x.Length );
	}

	/// <summary>
	/// Run the samples in the tape's Input. With a memory they're in order of time: every player's first step, then every player's second.
	/// </summary>
	/// <param name="start">What each player remembers at the start, if they remember anything.</param>
	/// <param name="fresh">For each sample, whether it's the start of a new round, with nothing remembered.</param>
	public float[] Forward( Tape t, int players, int moments = 1, float[] start = null, bool[] fresh = null )
	{
		var samples = players * moments;
		foreach ( var (s, strip) in steps[0] ) Go( t, s, strip, 0, samples );
		for ( var first = 0; first < samples && remembers > 0; first += players )
		{
			for ( var n = first; n < first + players; n++ )
			{
				var was = t.Values[recalled].AsSpan( n * remembers, remembers );
				if ( fresh[n] ) was.Clear();
				else if ( first == 0 ) start.AsSpan( n * remembers, remembers ).CopyTo( was );
				else t.Remembered( n - players, was );
			}
			foreach ( var (s, strip) in steps[1] ) Go( t, s, strip, first, players );
		}
		foreach ( var (s, strip) in steps[2] ) Go( t, s, strip, 0, samples );
		return t.Output;
	}

	/// <summary>Add these samples' gradients, given the errors already written to OutputError.</summary>
	public void Backward( Tape t, int players, int moments = 1, bool[] fresh = null )
	{
		var samples = players * moments;
		for ( var row = 0; row < rows.Length; row++ )
			if ( row != Plan.Out.Of ) Array.Clear( t.Errors[row], 0, samples * rows[row] );
		t.HasGradient = true;

		void Back( int part, int first, int count )
		{
			for ( var n = steps[part].Length - 1; n >= 0; n-- ) Go( t, steps[part][n].Do, steps[part][n].Strip, first, count, true );
		}
		Back( 2, 0, samples );
		for ( var first = samples - players; first >= 0 && remembers > 0; first -= players )
		{
			Back( 1, first, players );

			// What was remembered came from the moment before, unless that was another round
			for ( var n = first; n < first + players && first > 0; n++ )
				if ( !fresh[n] ) foreach ( var (was, now) in kept ) Rows.Change<AddScaled>( t.Of( t.Errors, now, n - players ), t.Of( t.Errors, was, n ) );
		}
		Back( 0, 0, samples );

		// By now it's known how wrong everything was that came out of every layer, for every sample
		foreach ( var part in steps ) foreach ( var (s, strip) in part ) if ( s.Op == Op.Layer ) Gather( t, s, strip, samples );
	}

	// --- Each of the operations, and the way back ---

	/// <summary>Take some samples through a step, or back through it, to how wrong what went into it was.</summary>
	void Go( Tape t, in Plan.Step s, in Strip strip, int first, int count, bool back = false )
	{
		if ( s.Op != Op.Layer )
		{
			for ( var n = first; n < first + count; n++ )
			{
				Span<float> to = t.Of( t.Values, s.To, n ), a = t.Of( t.Values, s.A, n ), b = t.Of( t.Values, s.B, n );
				if ( back ) Undo( s, to, a, b, t.Of( t.Errors, s.To, n ), t.Of( t.Errors, s.A, n ), t.Of( t.Errors, s.B, n ) );
				else Do( s, to, a, b );
			}
			return;
		}
		if ( !back ) Across( t, s, strip, first, count );
		if ( s.Then != Op.See )
			foreach ( var some in Together( s.To, first, count ) )
				if ( back ) Slope( t.Errors[s.To.Of].AsSpan( some ), t.Values[s.To.Of].AsSpan( some ), s.Then );
				else Curve( t.Values[s.To.Of].AsSpan( some ), s.Then );
		if ( back && s.A.Of != 0 ) Multiply( s, t.Errors, s.To, s.A, strip.Back, first, count, false );
	}

	/// <summary>The same as a <see cref="Thinker"/> does. Nothing that runs in s&amp;box is allowed to do it this fast.</summary>
	static void Do( in Plan.Step s, Span<float> to, ReadOnlySpan<float> a, ReadOnlySpan<float> b )
	{
		switch ( s.Op )
		{
			case Op.Tanh or Op.Sigmoid:
				a.CopyTo( to );
				Curve( to, s.Op );
				break;
			case Op.Add: Rows.Change<Plus>( to, a, b, by: s.By ); break;
			case Op.Times:
				if ( b.Length == 1 ) Rows.Change<Scaled>( to, a, by: b[0] );
				else Rows.Change<Product>( to, a, b );
				break;
			case Op.Norm or Op.Unit:
				Rows.Change<Scaled>( to, to, by: Measure( a, s.Op, to ) );
				break;
			case Op.Softmax: Scores.ToChances( a, to ); break;
			case Op.Multiply:
				var (deep, wide) = s.Across;
				to.Clear();
				for ( var row = 0; row < s.Number; row++ )
					if ( wide == 1 ) to[row] = Rows.Dot( a.Slice( row * deep, deep ), b );
					else for ( var d = 0; d < deep; d++ ) Rows.Change<AddScaled>( to.Slice( row * wide, wide ), b.Slice( d * wide, wide ), by: a[row * deep + d] );
				break;
			case Op.Join: a.CopyTo( to ); break;
		}
	}

	/// <summary>How wrong what went into a step was, from how wrong what came out of it was. It adds to whatever else was wrong with it.</summary>
	static void Undo( in Plan.Step s, ReadOnlySpan<float> to, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> wrong, Span<float> aWrong, Span<float> bWrong )
	{
		switch ( s.Op )
		{
			case Op.Tanh or Op.Sigmoid:
				Slope( wrong, to, s.Op );
				if ( s.To != s.A ) Rows.Change<AddScaled>( aWrong, wrong );
				break;
			case Op.Add:
				Rows.Change<AddScaled>( aWrong, wrong );
				Rows.Change<AddScaled>( bWrong, wrong, by: s.By );
				break;
			case Op.Times:
				if ( b.Length == 1 )
				{
					Rows.Change<AddScaled>( aWrong, wrong, by: b[0] );
					bWrong[0] += Rows.Dot( wrong, a );
					break;
				}
				Rows.Change<AddProduct>( aWrong, wrong, b );
				Rows.Change<AddProduct>( bWrong, wrong, a );
				break;
			case Op.Norm or Op.Unit:
				// Only a change of direction matters, because however large they are they're all scaled to the same length
				var scale = Measure( a, s.Op, stackalloc float[a.Length] );
				Rows.Change<AddScaled>( aWrong, wrong, by: scale );
				Rows.Change<AddScaled>( aWrong, to, by: -scale * Rows.Dot( wrong, to ) / (s.Op == Op.Norm ? a.Length : 1) );
				if ( s.Op == Op.Norm ) Rows.Change<Shifted>( aWrong, by: -scale * Fast.Sum( wrong ) / a.Length );
				break;
			case Op.Softmax:
				var usual = Rows.Dot( wrong, to );
				Rows.Change<AddProduct>( aWrong, wrong, to );
				Rows.Change<AddScaled>( aWrong, to, by: -usual );
				break;
			case Op.Multiply:
				var (deep, wide) = s.Across;
				for ( var row = 0; row < s.Number; row++ )
					if ( wide == 1 )
					{
						Rows.Change<AddScaled>( aWrong.Slice( row * deep, deep ), b, by: wrong[row] );
						Rows.Change<AddScaled>( bWrong, a.Slice( row * deep, deep ), by: wrong[row] );
					}
					else for ( var d = 0; d < deep; d++ )
					{
						aWrong[row * deep + d] += Rows.Dot( wrong.Slice( row * wide, wide ), b.Slice( d * wide, wide ) );
						Rows.Change<AddScaled>( bWrong.Slice( d * wide, wide ), wrong.Slice( row * wide, wide ), by: a[row * deep + d] );
					}
				break;
			case Op.Join: Rows.Change<AddScaled>( aWrong, wrong ); break;
		}
	}

	static void Curve( Span<float> x, Op op ) { if ( op == Op.Tanh ) Rows.Change<Squash>( x ); else Rows.Change<Gate>( x ); }
	static void Slope( Span<float> wrong, ReadOnlySpan<float> x, Op op ) { if ( op == Op.Tanh ) Rows.Change<Slope>( wrong, x ); else Rows.Change<GateSlope>( wrong, x ); }

	/// <summary>What some numbers are to be scaled by, and how far each is from where they're measured from.</summary>
	static float Measure( ReadOnlySpan<float> x, Op op, Span<float> off )
	{
		x.CopyTo( off );
		if ( op == Op.Norm ) Rows.Change<Shifted>( off, by: -Fast.Sum( x ) / x.Length );
		return 1f / MathF.Sqrt( Rows.Dot( off, off ) / (op == Op.Unit ? 1 : x.Length) + Plan.NormFloor );
	}

	/// <summary>A step's layer, and how long the rows are that it takes from and that it puts something into.</summary>
	(Layer Layer, int From, int To) Sizes( in Plan.Step s ) => (layers[s.Number], rows[s.A.Of], rows[s.To.Of]);

	/// <summary>Where a block is for some samples: all in one if there's nothing between them, and otherwise one at a time.</summary>
	IEnumerable<Range> Together( Block x, int first, int count )
	{
		var (row, whole) = (rows[x.Of], x.Length == rows[x.Of]);
		for ( var n = first; n < first + count; n += whole ? count : 1 ) yield return new( n * row + x.At, n * row + x.At + x.Length * (whole ? count : 1) );
	}

	/// <summary>Put some samples through a layer, or as much of it as can be done yet.</summary>
	void Across( Tape t, in Plan.Step s, in Strip strip, int first, int count )
	{
		var (l, _, to) = Sizes( s );
		if ( s.Starts )
			for ( var n = first; n < first + count; n++ ) Array.Copy( Parameters, l.Biases, t.Values[s.To.Of], n * to + s.To.At, l.To );
		Multiply( s, t.Values, s.A, s.To, strip.Across, first, count, true );
	}

	/// <summary>Add one block times a layer's weights to another, or on the way back, times the same weights on their side.</summary>
	/// <param name="ready">Where those weights are among the packed ones.</param>
	void Multiply( in Plan.Step s, float[][] all, Block a, Block b, int ready, int first, int count, bool across )
	{
		var (l, from, to) = (layers[s.Number], rows[a.Of], rows[b.Of]);
		fixed ( float* x = &all[a.Of][first * from + a.At], y = &all[b.Of][first * to + b.At], w = &Parameters[l.Weights + s.First] )
			if ( packed is null ) Matrix.MultiplyAdd( count, b.Length, a.Length, x, from, false, w, l.From, across, y, to );
			else Matrix.MultiplyAdd( count, b.Length, a.Length, x, from, 1, packed.Start + ready, y, to );
	}

	/// <summary>How many samples' gradients are added up at once, so that what's needed fits in the processor's nearest memory.</summary>
	const int Deep = 256;

	/// <summary>Add up the gradient of a layer's weights, given what went in and how wrong what came out was.</summary>
	void Gather( Tape t, in Plan.Step s, in Strip strip, int count )
	{
		var (l, from, to) = Sizes( s );
		fixed ( float* x = &t.Values[s.A.Of][s.A.At], wrong = &t.Errors[s.To.Of][s.To.At], g = &t.Gradient[l.Weights + s.First] )
			if ( packed is null ) Matrix.MultiplyAdd( l.To, s.A.Length, count, wrong, to, true, x, from, false, g, l.From );
			else
				for ( int n = 0, some; n < count; n += some )
				{
					some = Math.Min( Deep, count - n );
					Matrix.Pack( x + n * from, some, s.A.Length, from, 1, t.Strip.Start );
					Matrix.MultiplyAdd( l.To, s.A.Length, some, wrong + n * to, 1, to, t.Strip.Start, g, l.From );
				}
		for ( var n = 0; n < count && s.Starts; n++ ) Rows.Change<AddScaled>( t.Gradient.AsSpan( l.Biases, l.To ), t.Of( t.Errors, s.To, n ) );
	}

	// --- Adam, here and on the card ---

	/// <summary>How much of the running averages of the gradient and of its square stays each step, and how much is new.</summary>
	internal const float Stays = 0.9f, New = 0.1f, SquareStays = 0.999f, SquareNew = 0.001f;
	internal const float Epsilon = 1e-5f;

	/// <summary>The longest a network's gradient can be, and how much faster the one that judges learns than the one that plays.</summary>
	internal const float LongestGradient = 0.5f, JudgePace = 2f;

	// --- Learning. Each worker handles one slice of the weights, so the slices can be done side by side ---

	const int SliceSize = 4096;
	public int Slices => (Parameters.Length + SliceSize - 1) / SliceSize;
	(int From, int Length) Slice( int slice ) => (slice * SliceSize, Math.Min( SliceSize, Parameters.Length - slice * SliceSize ));

	/// <summary>Add every tape's gradient into the first, clearing the others. Returns its squared length.</summary>
	public double SumSlice( ReadOnlySpan<Tape> tapes, int slice )
	{
		var (from, length) = Slice( slice );
		var sum = tapes[0].Gradient.AsSpan( from, length );
		foreach ( var t in tapes[1..] )
		{
			Rows.Change<AddScaled>( sum, t.Gradient.AsSpan( from, length ) );
			Array.Clear( t.Gradient, from, length );
		}
		return Rows.Dot( sum, sum );
	}

	public void BeginStep() => count[0]++;

	/// <summary>One step of Adam, with the gradient limited to a length, after <see cref="SumSlice"/> and <see cref="BeginStep"/>.</summary>
	/// <param name="squaredLength">What every slice's length came to.</param>
	public void StepSlice( Tape summed, int slice, float rate, double squaredLength, float maxLength )
	{
		var (from, length) = Slice( slice );
		var clip = (float)Math.Min( 1.0, maxLength / (Math.Sqrt( squaredLength ) + 1e-8) );
		var c1 = rate / (1f - MathF.Pow( Stays, count[0] ));
		var c2 = 1f / (1f - MathF.Pow( SquareStays, count[0] ));
		Span<float> p = Parameters.AsSpan( from, length ), m = mean.AsSpan( from, length ), v = square.AsSpan( from, length ), g = summed.Gradient.AsSpan( from, length );
		Rows.Change<Fade9>( m, g, by: clip );
		Rows.Change<Fade999>( v, g, by: clip );
		var (i, n) = (0, V.Count);
		for ( ; i + n <= length; i += n )
			(new V( p.Slice( i, n ) ) - new V( m.Slice( i, n ) ) * c1 / (Vector.SquareRoot( new V( v.Slice( i, n ) ) * c2 ) + new V( Epsilon ))).CopyTo( p.Slice( i, n ) );
		for ( ; i < length; i++ ) p[i] -= c1 * m[i] / (MathF.Sqrt( v[i] * c2 ) + Epsilon);
		g.Clear();
	}

	/// <summary>Everything it takes to carry on training.</summary>
	internal (string, Array)[] Pieces( string whose ) => [($"{whose}.weights", Parameters), ($"{whose}.average gradients", mean), ($"{whose}.squared gradients", square), ($"{whose}.steps", count)];

	/// <summary>Lists like that, as they go in a package.</summary>
	internal static IEnumerable<(string, int[], Array)> Flat( IEnumerable<(string Name, Array All)> lists ) => lists.Select( x => (x.Name, new[] { x.All.Length }, x.All) );

	/// <summary>Copy them back out of one. If any of them isn't there as it should be, nothing's copied and its name is returned.</summary>
	internal static string Restore( Dictionary<string, (int[] Shape, Array All)> pieces, IEnumerable<(string Name, Array All)> lists )
	{
		var wanted = lists.ToArray();
		foreach ( var (name, all) in wanted )
			if ( !pieces.TryGetValue( name, out var saved ) || saved.All.Length != all.Length || saved.All.GetType() != all.GetType() || saved.Shape.Length != 1 ) return name;
		foreach ( var (name, all) in wanted ) Array.Copy( pieces[name].All, all, all.Length );
		return null;
	}
}
