using System;
using System.Collections.Generic;
using Sandbox;

namespace Sandbrain;

/// <summary>A <see cref="Throat"/> in the world, so that others can hear it.</summary>
public sealed class Mouth
{
	public Throat Throat { get; init; } = new();

	/// <summary>Changes what others hear, for finding out what it means to them. Its owner hears themselves as usual.</summary>
	public Action<float[]> Garble;

	/// <summary>Who hears the garbled version. Everybody else hears it as it is.</summary>
	public Func<GameObject, bool> GarbledFor = _ => true;

	const float Piece = 0.1f;
	readonly float[] sum = new float[Acoustics.Bands], piece = new float[Acoustics.Bands];
	float gathered;
	int heard;

	/// <summary>Call this every physics tick. The sound goes out a tenth of a second at a time.</summary>
	public void Step( Scene scene, Vector3 mouth, GameObject self )
	{
		Throat.Step( Time.Delta );
		gathered += Time.Delta;

		// Listening in twice for each piece is enough to catch it changing
		if ( gathered < Piece * (heard + 1) * 0.5f - 0.0001f ) return;
		Throat.Sound( piece );
		for ( var b = 0; b < sum.Length; b++ ) sum[b] += piece[b] * 0.5f;
		if ( ++heard < 2 ) return;
		heard = 0;
		gathered -= Piece;
		var reach = 0f;
		foreach ( var x in sum ) reach += x;
		if ( reach > 100f )
		{
			void Say( float[] said, Func<GameObject, bool> to ) => Noises.Make( scene, mouth, MathF.Sqrt( reach ), "voice", self, said, Piece, to );
			var garbled = sum.AsSpan().ToArray();
			Garble?.Invoke( garbled );
			Say( sum.AsSpan().ToArray(), Garble is null ? null : who => who == self || !GarbledFor( who ) );
			if ( Garble is not null ) Say( garbled, who => who != self && GarbledFor( who ) );
		}
		Array.Clear( sum );
	}

	public void Hush() { Throat.Relax(); Array.Clear( sum ); }
}

/// <summary>
/// Hearing as it really is: two ears, and how loud each pitch is in each of them. Nothing says what a sound is or where it
/// came from. Everything arrives mixed together, their own voice included, and they have to make sense of it.
/// </summary>
public sealed class RawEars
{
	/// <summary>How many moments they hear between one decision and the next.</summary>
	public int Moments { get; init; } = 2;

	/// <summary>How long that is altogether. It should be the time between their decisions.</summary>
	public float Seconds { get; init; } = 0.2f;

	/// <summary>How much hiss there always is. Anything quieter than this is lost in it.</summary>
	public float Hiss { get; init; } = 0.4f;

	/// <summary>How loud each pitch was: for each moment, the left ear from low to high, and then the right.</summary>
	public float[] Heard { get; private set; } = [];
	readonly Dictionary<GameObject, (float Distance, float Walls)> ways = new();

	public void Listen( Senses see, Scene scene, Transform head, GameObject self )
	{
		const int bands = Acoustics.Bands;
		if ( Heard.Length == 0 ) Heard = new float[Moments * 2 * bands];
		Array.Clear( Heard );
		var noises = scene.GetSystem<Noises>();
		var moment = Seconds / Moments;
		ways.Clear();
		foreach ( var sound in noises.Recent )
		{
			// It began this long ago, and went on for a while
			var (began, ended) = (sound.Since, sound.Since - sound.Lasts);
			if ( ended >= Seconds || sound.HeardBy?.Invoke( self ) == false ) continue;

			sound.Bands ??= Acoustics.Burst( sound.Loudness, 250f, 1.5f );
			var mine = sound.By == self;
			var towards = sound.Position - head.Position;
			if ( !mine && towards.LengthSquared > sound.Loudness * sound.Loudness * 4f ) continue;

			// Everything somebody does comes from about the same place, so it takes about the same way here
			(float Distance, float Walls) way = default;
			var known = !mine && sound.By is not null && ways.TryGetValue( sound.By, out way );
			var (distance, walls) = mine ? (120f, 0f) : known ? way : noises.Route is { } route ? route( sound.Position, head.Position )
				: (towards.Length, scene.GetSystem<Surroundings>().Clear( head.Position, sound.Position + Vector3.Up * 20f, self, sound.By ) ? 0f : 1f);
			if ( !mine && !known && sound.By is not null ) ways[sound.By] = (distance, walls);
			var local = head.Rotation.Inverse * towards.Normal;
			for ( var m = 0; m < Moments; m++ )
			{
				// Moments run from the oldest to the latest
				var (from, to) = (Seconds - m * moment, Seconds - (m + 1) * moment);
				var share = (MathF.Min( began, from ) - MathF.Max( ended, to )) / moment;
				if ( share <= 0f ) continue;
				var ears = Heard.AsSpan( m * 2 * bands, 2 * bands );
				Acoustics.Reach( sound.Bands, distance, walls, mine ? 0f : local.x, mine ? 0f : local.y, ears[..bands], ears[bands..], MathF.Min( share, 1f ) );
			}
		}
		for ( var i = 0; i < Heard.Length; i++ )
			Heard[i] = Acoustics.Loudness( Heard[i] + Hiss * Game.Random.Float() );
		see.Add( "ears", Heard );
	}
}
