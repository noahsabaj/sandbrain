using System;
using System.Linq;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// Somebody who thinks with a <see cref="NeuralNet"/>: what they're looking at, what they make of it, and what they remember. Put
/// numbers in <see cref="Input"/>, call <see cref="Think"/>, and read <see cref="Output"/>. Everybody needs one of their own.
/// <para>
/// A new one has a clear head. So when somebody's round is over, or they should forget everything, they get a new one.
/// </para>
/// </summary>
public sealed class Thinker
{
	/// <summary>Write what they should look at here.</summary>
	public float[] Input { get; private set; }

	/// <summary>The latest answer.</summary>
	public float[] Output => values[net.Plan.Out.Of];

	/// <summary>Everything they remember, in case it has to be kept somewhere. Thinking changes it.</summary>
	public float[] Remembered { get; private set; }

	/// <summary>What they made of what they saw in the latest thought, and what they remember, which is what they decided by.</summary>
	public ReadOnlySpan<float> OnItsMind => Of( net.Plan.Mind );

	/// <summary>What they know. If they're given a new network of the same shape, they carry on with what they remember.</summary>
	public NeuralNet Net
	{
		get => net;
		set
		{
			if ( net is null || (net.Plan != value.Plan && $"{net.Plan}" != $"{value.Plan}") )
			{
				var plan = value.Plan;
				var size = plan.Remembers;
				(Input, Remembered, next) = (new float[plan.Seen.Length], new float[size], new float[size]);
				var rows = plan.Rows;
				var recall = plan.Recalled;
				values = new float[rows.Length][];
				for ( int i = 0; i < rows.Length; i++ )
					values[i] = i == recall ? Remembered : rows[i] == 0 ? Array.Empty<float>() : new float[rows[i]];
				sums = Array.ConvertAll( plan.SumSizes, x => new Float4[x] );
				spare = null;
			}
			net = value;
			if ( net.Spread is null ) values[0] = Input;
			else if ( values[0] == Input ) values[0] = new float[Input.Length];
		}
	}
	NeuralNet net;

	/// <summary>What they had their latest thought with.</summary>
	internal NeuralNet ThoughtWith { get; private set; }

	// Every row of numbers in the plan, and what each layer comes to before it's put in its place
	float[][] values;
	float[] next;
	Float4[][] sums, spare;
	Span<float> Of( Block x ) => values[x.Of].AsSpan( x.At, x.Length );

	/// <summary>For optional diagnostics in the same assembly. Only inspect blocks retained in the compiled plan.</summary>
	internal ReadOnlySpan<float> Activation( Block block ) => Of( block );

	// Keep the destination's array identities. A trainer can use every activation of the chosen branch,
	// including normalized inputs and the features exposed through OnItsMind.
	internal void Accept( Thinker chosen )
	{
		if ( net != chosen.net || chosen.ThoughtWith != net ) throw new InvalidOperationException( "Incompatible thought." );
		if ( net.Spread is not null ) chosen.Input.CopyTo( Input, 0 );
		for ( int i = 0; i < values.Length; i++ )
			if ( values[i].Length != 0 ) chosen.values[i].CopyTo( values[i], 0 );
		ThoughtWith = net;
	}

	public Thinker( NeuralNet net ) => Net = net;

	public float[] Think()
	{
		Together( [this] );
		return Output;
	}

	/// <summary>
	/// Any number of characters think about their own <see cref="Input"/>, all with the same network. Four together take about half as long as
	/// one after another.
	/// </summary>
	public static void ThinkTogether( ReadOnlySpan<Thinker> all )
	{
		for ( ; all.Length > 4; all = all[4..] ) Together( all[..4] );
		if ( all.Length > 0 ) Together( all );
	}

	static void Together( ReadOnlySpan<Thinker> some )
	{
		var net = some[0].net;
		foreach ( var t in some )
		{
			if ( t.net != net ) throw new InvalidOperationException( "Only those who think with the same network can think together" );
			if ( net.Spread is not null ) t.Rescale();
		}
		foreach ( var part in net.Plan.Steps )
			foreach ( var s in part )
				if ( s.Op == Op.Layer ) Layer( some, s );
				else foreach ( var t in some ) t.Do( s );
		foreach ( var t in some )
		{
			// All of it before any of it's changed, because one memory can be of what another one was
			foreach ( var (was, now) in net.Plan.Kept ) t.Of( now ).CopyTo( t.next.AsSpan( was.At ) );
			t.next.CopyTo( t.Remembered, 0 );
			t.ThoughtWith = net;
		}
	}

	/// <summary>Take in what they're looking at, as how far each number is from its usual middle.</summary>
	void Rescale()
	{
		ReadOnlySpan<float> x = Input, middle = net.Middle, over = net.Over;
		for ( var i = 0; i < x.Length; i += 4 ) Put( (Four( x, i ) - Four( middle, i )) * Four( over, i ), values[0], i, x.Length - i );
	}

	/// <summary>Put everybody through one layer, or as much of it as can be done yet.</summary>
	static void Layer( ReadOnlySpan<Thinker> some, in Plan.Step s )
	{
		var (l, first, use) = (some[0].net.Layers[s.Number], some[0], s.Use);
		if ( s.Starts ) foreach ( var t in some ) Array.Copy( l.Biases, t.sums[use], l.Biases.Length );

		// With three, somebody's sums are done again as well, and nobody looks at them
		if ( some.Length > 2 )
			Fast.AddInputs( first.Of( s.A ), some[1].Of( s.A ), some[2].Of( s.A ), some[^1].Of( s.A ), l.Weights, s.First, l.From, first.sums[use], some[1].sums[use], some[2].sums[use],
				some.Length > 3 ? some[3].sums[use] : (first.spare ??= first.sums.Select( x => new Float4[x.Length] ).ToArray())[use] );
		else foreach ( var t in some ) Fast.AddInputs( t.Of( s.A ), l.Weights, s.First, l.From, t.sums[use] );
		if ( !s.Ends ) return;
		foreach ( var t in some )
		{
			var (sum, to) = (t.sums[use], t.values[s.To.Of]);
			for ( var i = 0; i < s.To.Length; i += 4 ) Put( s.Then == Op.Tanh ? Fast.Tanh( sum[i / 4] ) : s.Then == Op.Sigmoid ? Fast.Sigmoid( sum[i / 4] ) : sum[i / 4], to, s.To.At + i, s.To.Length - i );
		}
	}

	// Four numbers at a time, or however many are left
	static Float4 Four( ReadOnlySpan<float> x, int at )
	{
		if ( at + 4 > x.Length ) return new( x[at], at + 1 < x.Length ? x[at + 1] : 0f, at + 2 < x.Length ? x[at + 2] : 0f, 0f );
		var four = x.Slice( at, 4 );
		return new( four[0], four[1], four[2], four[3] );
	}
	static void Put( Float4 from, float[] to, int at, int left )
	{
		if ( left >= 4 ) from.CopyTo( to, at );
		else for ( var i = 0; i < left; i++ ) to[at + i] = from[i];
	}
	static float Dot( ReadOnlySpan<float> a, ReadOnlySpan<float> b )
	{
		var sum = Float4.Zero;
		for ( var i = 0; i < a.Length; i += 4 ) sum += Four( a, i ) * Four( b, i );
		return Float4.Dot( sum, Float4.One );
	}

	void Do( in Plan.Step s )
	{
		Span<float> to = Of( s.To ), a = Of( s.A ), b = s.B.Length > 0 ? Of( s.B ) : default;
		var (row, at, length) = (values[s.To.Of], s.To.At, s.To.Length);
		switch ( s.Op )
		{
			case Op.Tanh: for ( var i = 0; i < length; i += 4 ) Put( Fast.Tanh( Four( a, i ) ), row, at + i, length - i ); break;
			case Op.Sigmoid: for ( var i = 0; i < length; i += 4 ) Put( Fast.Sigmoid( Four( a, i ) ), row, at + i, length - i ); break;
			case Op.Add: for ( var i = 0; i < length; i += 4 ) Put( Four( a, i ) + Four( b, i ) * s.By, row, at + i, length - i ); break;
			case Op.Times: for ( var i = 0; i < length; i += 4 ) Put( Four( a, i ) * (b.Length == 1 ? new Float4( b[0] ) : Four( b, i )), row, at + i, length - i ); break;
			case Op.Norm or Op.Unit:
				var middle = s.Op == Op.Unit ? 0f : Average( a );
				var size = 1e-6f;
				foreach ( var x in a ) size += (x - middle) * (x - middle) / (s.Op == Op.Unit ? 1 : a.Length);
				size = 1f / MathF.Sqrt( size );
				for ( var i = 0; i < to.Length; i++ ) to[i] = (a[i] - middle) * size;
				break;
			case Op.Softmax: Scores.ToChances( a, to ); break;
			case Op.Multiply:
				var (deep, wide) = s.Across;
				if ( wide > 1 ) to.Clear();
				for ( var n = 0; n < s.Number; n++ )
					if ( wide == 1 ) to[n] = Dot( a.Slice( n * deep, deep ), b );
					else for ( var d = 0; d < deep; d++ )
						for ( var i = 0; i < wide; i += 4 ) Put( Four( to.Slice( n * wide, wide ), i ) + Four( b.Slice( d * wide, wide ), i ) * a[n * deep + d], row, at + n * wide + i, wide - i );
				break;
			case Op.Join: a.CopyTo( to ); break;
		}
	}
	static float Average( ReadOnlySpan<float> x ) { var sum = 0f; foreach ( var v in x ) sum += v; return sum / x.Length; }

	/// <summary>What goes into one of the layers, when it's just one after another.</summary>
	internal ReadOnlySpan<float> Into( int layer ) => Of( net.Plan.Steps[0][layer].A );
}
