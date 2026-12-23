using System;

namespace Sandbrain;

/// <summary>
/// Sound as it reaches an ear: how much there is at each pitch, from low to high. There's nothing here about what a sound
/// means or what made it. Every sound is a list of <see cref="Bands"/> numbers, and mixtures are just added together.
/// </summary>
public static class Acoustics
{
	/// <summary>How finely pitch is heard.</summary>
	public const int Bands = 20;
	const float Lowest = 80f, Highest = 7000f;

	/// <summary>The pitch at the bottom of each band, in Hz, and at the top of the last. They're evenly spaced to the ear.</summary>
	public static readonly float[] Edges = MakeEdges();

	/// <summary>The pitch in the middle of each band.</summary>
	public static readonly float[] Middles = MakeMiddles();

	static float[] MakeMiddles()
	{
		var all = new float[Bands];
		for ( var b = 0; b < Bands; b++ ) all[b] = (Edges[b] + Edges[b + 1]) * 0.5f;
		return all;
	}

	static float[] MakeEdges()
	{
		static float ToEar( float hz ) => MathF.Log( 1f + hz / 700f );
		var edges = new float[Bands + 1];
		for ( var i = 0; i <= Bands; i++ )
			edges[i] = 700f * (MathF.Exp( ToEar( Lowest ) + (ToEar( Highest ) - ToEar( Lowest )) * i / Bands ) - 1f);
		return edges;
	}

	// How much air and walls take from each band, and how much the head and the backs of the ears get in the way
	static readonly float[] air = Each( h => 0.00005f + 0.0008f * h * h ), wall = Each( h => (0.5f + 2.2f * h) * MathF.Log( 10f ) ), behind = Each( h => 0.5f * h ), beside = Each( h => 0.25f + 0.7f * h );

	/// <summary>Something for each band, from how high it is: 0 to 1.</summary>
	static float[] Each( Func<float, float> work )
	{
		var all = new float[Bands];
		for ( var b = 0; b < Bands; b++ ) all[b] = work( (b + 0.5f) / Bands );
		return all;
	}

	/// <summary>
	/// A sound that isn't a voice: a thump, a creak, a clatter.
	/// </summary>
	/// <param name="reach">How far away it could be heard if it were all at one pitch.</param>
	/// <param name="pitch">The middle of it, in Hz.</param>
	/// <param name="octaves">How spread out it is around that. Wide is noisy.</param>
	public static float[] Burst( float reach, float pitch, float octaves )
	{
		var sound = new float[Bands];
		var total = 0f;
		for ( var b = 0; b < Bands; b++ )
		{
			var off = MathF.Log2( MathF.Sqrt( Edges[b] * Edges[b + 1] ) / pitch ) / octaves;
			total += sound[b] = MathF.Exp( -off * off * 0.5f );
		}
		for ( var b = 0; b < Bands; b++ ) sound[b] *= reach * reach / total;
		return sound;
	}

	/// <summary>Add what reaches each ear of somebody from a sound.</summary>
	/// <param name="sound">The power in each band. At this many units squared away, it can just be heard.</param>
	/// <param name="walls">How much is in the way: 0 for nothing, 1 for a wall. High pitches are stopped most.</param>
	/// <param name="ahead">Which way it is from the head: 1 for straight ahead, -1 for behind.</param>
	/// <param name="left">1 for straight out to the left, -1 for the right.</param>
	public static void Reach( ReadOnlySpan<float> sound, float distance, float walls, float ahead, float left, Span<float> leftEar, Span<float> rightEar, float share = 1f )
	{
		distance = MathF.Max( distance, 20f );
		share /= distance * distance;
		var (back, right, wrong) = (MathF.Max( 0f, -ahead ), MathF.Max( 0f, -left ), MathF.Max( 0f, left ));
		for ( var b = 0; b < Bands; b++ )
		{
			// Air and walls both take the top off a sound. Anything far too quiet to hear can be skipped
			var power = share * sound[b];
			if ( power < 0.01f ) continue;
			power *= MathF.Exp( -distance * air[b] - walls * wall[b] ) * (1f - behind[b] * back);
			leftEar[b] += power * (1f - beside[b] * right);
			rightEar[b] += power * (1f - beside[b] * wrong);
		}
	}

	/// <summary>How loud that much seems, from 0 to about 1. Ears notice ratios rather than amounts.</summary>
	public static float Loudness( float power ) => MathF.Log10( 1f + power ) / 3f;
}

/// <summary>
/// Something to make sounds with. It has five muscles, and any way of moving them makes some sound or other: hums, hisses,
/// clicks, shrieks, vowels. It has no idea what a word is. If its owner comes to mean something by a sound, that's
/// between them and whoever's listening.
/// </summary>
public sealed class Throat
{
	/// <summary>Breath, pitch, roughness, how open the mouth is, and how far forward the tongue is.</summary>
	public const int Muscles = 5;

	/// <summary>How finely each muscle can be held.</summary>
	public const int Levels = 7;

	/// <summary>How far away the loudest sound could be heard.</summary>
	public float Loudest { get; init; } = 1500f;

	/// <summary>How big its owner is. Smaller ones have higher voices, but there's plenty that both can do.</summary>
	public float Size { get; init; } = 1f;

	readonly float[] now = new float[Muscles], aim = new float[Muscles];

	/// <summary>How much weaker each overtone is than the one before.</summary>
	static readonly float[] fading = MakeFading();
	static float[] MakeFading()
	{
		var all = new float[41];
		for ( var n = 1; n <= 40; n++ ) all[n] = MathF.Pow( n, -1.4f );
		return all;
	}

	/// <summary>Where each muscle is, from 0 to 1.</summary>
	public ReadOnlySpan<float> Position => now;

	/// <summary>Start moving each muscle to one of its <see cref="Levels"/>.</summary>
	public void Move( ReadOnlySpan<byte> levels )
	{
		for ( var i = 0; i < Muscles; i++ ) aim[i] = levels[i] / (Levels - 1f);
	}

	/// <summary>Muscles take a moment to get anywhere, so sounds slide into each other.</summary>
	public void Step( float seconds )
	{
		var blend = 1f - MathF.Exp( -seconds / 0.045f );
		for ( var i = 0; i < Muscles; i++ ) now[i] += (aim[i] - now[i]) * blend;
		if ( now[0] < 0.01f && aim[0] == 0f ) now[0] = 0f;
	}

	public void Relax()
	{
		Array.Clear( now );
		Array.Clear( aim );
	}

	/// <summary>How far away it could be heard right now, if it were all at one pitch.</summary>
	public float Reach => Loudest * MathF.Pow( now[0], 1.8f );

	/// <summary>The pitch of the voice, in Hz.</summary>
	public float Pitch => 85f / Size * MathF.Pow( 2f, now[1] * 3.5f );

	float Roughness => now[2];

	/// <summary>What the shape of the mouth lets through, at some pitch.</summary>
	float Through( float hz )
	{
		float Ring( float at, float width ) { var off = (hz - at) / width; return 1f / (1f + off * off); }
		return 0.02f + Ring( Mouth, 90f + Mouth * 0.06f ) + 0.7f * Ring( Tongue, 110f + Tongue * 0.05f ) + 0.25f * Ring( 2900f / Size, 300f );
	}
	float Mouth => (270f + 650f * now[3]) / Size;
	float Tongue => (800f + 1700f * now[4]) / Size;

	/// <summary>What it sounds like right now: the power in each band, as <see cref="Acoustics.Reach"/> takes it.</summary>
	public void Sound( Span<float> bands )
	{
		bands.Clear();
		var reach = Reach;
		if ( reach < 1f ) return;

		// What the mouth lets through is about the same all across a band
		Span<float> through = stackalloc float[Acoustics.Bands];
		for ( var b = 0; b < through.Length; b++ ) through[b] = Through( Acoustics.Middles[b] );

		// The voice: a pitch and everything above it that rings along
		var (pitch, voice, total) = (Pitch, 1f - Roughness, 0f);
		var edges = Acoustics.Edges;
		if ( voice > 0.01f )
			for ( int n = 1, b = 0; n <= 40; n++ )
			{
				var hz = pitch * n;
				while ( b < Acoustics.Bands && edges[b + 1] < hz ) b++;
				if ( b >= Acoustics.Bands ) break;
				bands[b] += voice * voice * fading[n];
			}

		// Breath rushing through is a bit of everything
		for ( var b = 0; b < through.Length; b++ )
			total += bands[b] = (bands[b] + Roughness * Roughness * (edges[b + 1] - edges[b]) * 0.001f) * through[b];
		for ( var b = 0; b < Acoustics.Bands; b++ ) bands[b] *= reach * reach / total;
	}

	// --- For people to hear ---

	float phase;
	readonly float[] ring = new float[6];
	uint noise = 2463534242;

	/// <summary>The same sound as samples to play, from -1 to 1. Call it with one stretch after another.</summary>
	/// <param name="step">Move the muscles along as it goes. Leave it off if something else is calling <see cref="Step"/>.</param>
	public void Speak( Span<float> samples, int rate, bool step = false )
	{
		Span<float> at = stackalloc float[3], turn = stackalloc float[3], keep = stackalloc float[3], loud = [1f, 0.8f, 0.4f];
		for ( var i = 0; i < samples.Length; i++ )
		{
			if ( i % 32 == 0 )
			{
				if ( step ) Step( 32f / rate );
				(at[0], at[1], at[2]) = (Mouth, Tongue, 2900f / Size);
				for ( var f = 0; f < 3; f++ )
				{
					keep[f] = MathF.Exp( -MathF.PI * (90f + at[f] * 0.06f) / rate );
					turn[f] = 2f * keep[f] * MathF.Cos( MathF.PI * 2f * MathF.Min( at[f], rate * 0.45f ) / rate );
				}
			}
			phase += Pitch / rate;
			if ( phase >= 1f ) phase -= 1f;
			noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5;

			// Vocal folds open slowly and snap shut
			var folds = phase < 0.6f ? phase / 0.6f - 0.5f : 0.5f - (phase - 0.6f) / 0.4f;
			var source = folds * (1f - Roughness) + (noise / (float)uint.MaxValue - 0.5f) * Roughness * 1.4f;
			var sum = 0f;
			for ( var f = 0; f < 3; f++ )
			{
				var y = source * (1f - keep[f]) * 2f + turn[f] * ring[f * 2] - keep[f] * keep[f] * ring[f * 2 + 1];
				(ring[f * 2 + 1], ring[f * 2]) = (ring[f * 2], y);
				sum += y * loud[f];
			}
			samples[i] = MathF.Tanh( sum * 1.6f * MathF.Pow( now[0], 1.2f ) );
		}
	}
}
