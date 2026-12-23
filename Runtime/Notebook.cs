using System;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// A memory for facts that change. Each page is a small table that's written to and read from by likeness: something is
/// kept under a key, and anything like that key brings it back. Writing under the same key again replaces what was
/// there and leaves the rest of the page alone, so "the kitchen's empty" can become "somebody's in the kitchen".
/// <para>
/// It's the gated delta rule: a page S is changed to aS + b(v - aSk)k', and read with Sq. What to write, under which key,
/// how firmly, how quickly to fade, and what to look up are all worked out by the network.
/// </para>
/// </summary>
static class Notebook
{
	/// <summary>How many numbers a key has, and a note.</summary>
	public const int Width = 16;

	/// <summary>How much one page remembers.</summary>
	public const int PageSize = Width * Width;

	/// <summary>What the network decides for each page: what to look up, the key to write under, the note, how firmly to write it, and how much of the page to keep.</summary>
	public const int Orders = Width * 3 + 2;

	/// <summary>Write on one page, and then look something up. The orders are changed in place to what they come to.</summary>
	/// <param name="page">A row for each number in a note, a column for each in a key.</param>
	/// <returns>How much the lookup and the key were scaled by to make them the same length as any other.</returns>
	public static (float Look, float Key) Use( Span<float> orders, Span<float> page, Span<float> found )
	{
		Span<float> look = orders[..Width], key = orders.Slice( Width, Width ), note = orders.Slice( Width * 2, Width );
		var scales = (Normalize( look ), Normalize( key ));
		for ( var i = 0; i < Width; i++ ) note[i] = MathF.Tanh( note[i] );
		var firmly = orders[Width * 3] = Sigmoid( orders[Width * 3] );
		var kept = orders[Width * 3 + 1] = Sigmoid( orders[Width * 3 + 1] );

		Float4 k0 = Four( key, 0 ), k1 = Four( key, 4 ), k2 = Four( key, 8 ), k3 = Four( key, 12 );
		Float4 q0 = Four( look, 0 ), q1 = Four( look, 4 ), q2 = Four( look, 8 ), q3 = Four( look, 12 );
		for ( var row = 0; row < Width; row++ )
		{
			var line = page.Slice( row * Width, Width );
			Float4 s0 = Four( line, 0 ), s1 = Four( line, 4 ), s2 = Four( line, 8 ), s3 = Four( line, 12 );
			var there = Float4.Dot( s0, k0 ) + Float4.Dot( s1, k1 ) + Float4.Dot( s2, k2 ) + Float4.Dot( s3, k3 );
			var change = firmly * (note[row] - kept * there);
			s0 = s0 * kept + k0 * change; s1 = s1 * kept + k1 * change; s2 = s2 * kept + k2 * change; s3 = s3 * kept + k3 * change;
			Put( s0, line, 0 ); Put( s1, line, 4 ); Put( s2, line, 8 ); Put( s3, line, 12 );
			found[row] = Float4.Dot( s0, q0 ) + Float4.Dot( s1, q1 ) + Float4.Dot( s2, q2 ) + Float4.Dot( s3, q3 );
		}
		return scales;
	}

	static Float4 Four( ReadOnlySpan<float> x, int at ) => new( x[at], x[at + 1], x[at + 2], x[at + 3] );
	static void Put( Float4 from, Span<float> to, int at ) => (to[at], to[at + 1], to[at + 2], to[at + 3]) = (from.X, from.Y, from.Z, from.W);

	public static float Sigmoid( float x ) => 1f / (1f + MathF.Exp( -x ));

	static float Normalize( Span<float> x )
	{
		var sum = 1e-6f;
		foreach ( var v in x ) sum += v * v;
		var scale = 1f / MathF.Sqrt( sum );
		for ( var i = 0; i < x.Length; i++ ) x[i] *= scale;
		return scale;
	}
}
