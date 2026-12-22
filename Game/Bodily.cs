using System;
using System.Collections.Generic;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Sight, as a coarse picture: how near everything is in each direction, and what kind of thing it is. It's
/// finest straight ahead, like a real eye, and what's behind them or round a corner isn't in it.
/// </summary>
public sealed class Eyes
{
	/// <summary>How many directions across and down.</summary>
	public int Across { get; init; } = 15;
	public int Down { get; init; } = 5;

	/// <summary>How far round they can see, in degrees, and how far away.</summary>
	public float Width { get; init; } = 130f;
	public float Height { get; init; } = 60f;
	public float Range { get; init; } = 1500f;

	/// <summary>Tags of things they can tell apart. Everything else is just something in the way.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>The last picture: for each direction, how near the first thing is, then how near each kind is. 0 is nothing, 1 is touching.</summary>
	public float[] Picture { get; private set; } = [];

	Vector3[] directions;
	float[] yaws, pitches;

	/// <summary>What each direction holds.</summary>
	public int Layers => 1 + Kinds.Length;

	static float Bend( float x ) => x * (0.45f + 0.55f * x * x);

	void Prepare()
	{
		Picture = new float[Across * Down * Layers];
		(yaws, pitches) = (new float[Across], new float[Down]);
		for ( var x = 0; x < Across; x++ ) yaws[x] = Bend( 1f - (x + 0.5f) / Across * 2f ) * Width * 0.5f;
		for ( var y = 0; y < Down; y++ ) pitches[y] = Bend( (y + 0.5f) / Down * 2f - 1f ) * Height * 0.5f;
		directions = new Vector3[Across * Down];
		for ( var y = 0; y < Down; y++ )
			for ( var x = 0; x < Across; x++ )
				directions[y * Across + x] = new Angles( pitches[y], yaws[x], 0f ).Forward;
	}

	/// <summary>How near something is, from 0 at the edge of sight to 1.</summary>
	float Nearness( float distance ) => distance >= Range ? 0f : MathF.Max( 0f, 1f - MathF.Log( 1f + distance / 60f ) / MathF.Log( 1f + Range / 60f ) );

	/// <summary>Look around, and add what's seen to somebody's senses.</summary>
	/// <param name="eye">Where the eyes are, and which way they're facing.</param>
	/// <param name="self">Whoever's looking, so that they don't see themselves.</param>
	public void Look( Senses see, Scene scene, Transform eye, GameObject self )
	{
		if ( directions is null ) Prepare();
		Array.Clear( Picture );
		for ( var i = 0; i < directions.Length; i++ )
		{
			var hit = scene.Trace.Ray( eye.Position, eye.Position + eye.Rotation * directions[i] * Range ).IgnoreGameObjectHierarchy( self ).Run();
			if ( !hit.Hit ) continue;
			var near = Nearness( hit.Distance );
			Picture[i * Layers] = near;
			for ( var k = 0; k < Kinds.Length; k++ )
				if ( hit.GameObject.IsValid() && hit.GameObject.Tags.Has( Kinds[k] ) ) Picture[i * Layers + 1 + k] = near;
		}

		// Something small or far away can fall between those directions, so things that matter are looked for as well
		for ( var k = 0; k < Kinds.Length; k++ )
			foreach ( var thing in scene.FindAllWithTag( Kinds[k] ) )
			{
				if ( !thing.Active || thing == self || self.IsAncestor( thing ) || thing.IsAncestor( self ) || (thing.Parent is { } parent && parent.Tags.Has( Kinds[k] )) ) continue;
				var bounds = thing.GetBounds();
				var middle = bounds.Size.Length < 1f ? thing.WorldPosition + Vector3.Up * 36f : bounds.Center;
				var towards = middle - eye.Position;
				var distance = towards.Length;
				if ( distance > Range || distance < 1f ) continue;
				var angles = (eye.Rotation.Inverse * towards).EulerAngles;
				var (yaw, pitch) = (Angles.NormalizeAngle( angles.yaw ), Angles.NormalizeAngle( angles.pitch ));
				if ( MathF.Abs( yaw ) > Width * 0.5f || MathF.Abs( pitch ) > Height * 0.5f + 20f || !InSight( scene, eye.Position, middle, bounds.Size.z, self, thing ) ) continue;
				var at = (Closest( pitches, pitch ) * Across + Closest( yaws, yaw )) * Layers;
				var near = Nearness( distance );
				Picture[at] = MathF.Max( Picture[at], near );
				Picture[at + 1 + k] = MathF.Max( Picture[at + 1 + k], near );
			}
		see.Add( Picture );
	}

	/// <summary>Whether any of it shows: the middle, or near the top.</summary>
	static bool InSight( Scene scene, Vector3 eye, Vector3 middle, float height, GameObject self, GameObject thing )
	{
		foreach ( var up in new[] { 0f, height * 0.38f } )
		{
			var hit = scene.Trace.Ray( eye, middle + Vector3.Up * up ).IgnoreGameObjectHierarchy( self ).IgnoreGameObjectHierarchy( thing ).Run();
			if ( !hit.Hit ) return true;
		}
		return false;
	}

	static int Closest( float[] all, float x )
	{
		var best = 0;
		for ( var i = 1; i < all.Length; i++ )
			if ( MathF.Abs( all[i] - x ) < MathF.Abs( all[best] - x ) ) best = i;
		return best;
	}
}

/// <summary>
/// Hearing: how loud it is in each direction, for each kind of sound. Sounds are quieter through walls. Games without
/// a window have no real sound, so say when something makes a noise with <see cref="Noises.Make"/>.
/// </summary>
public sealed class Ears
{
	const int Directions = 8;

	/// <summary>Kinds of sound they can tell apart. Anything else they hear is just a noise.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>How loud it was in each of eight directions, going left from straight ahead: any noise, then each kind.</summary>
	public float[] Heard { get; private set; } = [];

	public void Listen( Senses see, Scene scene, Transform head, GameObject self )
	{
		var layers = 1 + Kinds.Length;
		if ( Heard.Length == 0 ) Heard = new float[Directions * layers];
		Array.Clear( Heard );
		foreach ( var sound in scene.GetSystem<Noises>().Recent )
		{
			if ( sound.By == self ) continue;
			var towards = sound.Position - head.Position;
			var distance = towards.Length;
			if ( distance > sound.Loudness ) continue;
			// Through a wall it sounds twice as far away
			if ( scene.Trace.Ray( head.Position, sound.Position + Vector3.Up * 20f ).IgnoreGameObjectHierarchy( self ).IgnoreGameObjectHierarchy( sound.By ).Run().Hit ) distance *= 2f;
			var loud = (1f - distance / sound.Loudness) * MathF.Exp( -sound.Since / 0.4f );
			if ( loud <= 0f ) continue;

			// Shared between the two nearest directions, so it can tell quite closely where it came from
			var turn = ((head.Rotation.Inverse * towards).EulerAngles.yaw + 360f) % 360f / 360f * Directions;
			var first = (int)turn;
			var kind = Array.IndexOf( Kinds, sound.Kind );
			foreach ( var (direction, share) in new[] { (first % Directions, 1f - (turn - first)), ((first + 1) % Directions, turn - first) } )
			{
				Heard[direction * layers] = MathF.Max( Heard[direction * layers], loud * share );
				if ( kind >= 0 ) Heard[direction * layers + 1 + kind] = MathF.Max( Heard[direction * layers + 1 + kind], loud * share );
			}
		}
		see.Add( Heard );
	}
}

/// <summary>Keeps the last second or so of noises.</summary>
public sealed class Noises : GameObjectSystem<Noises>
{
	internal sealed class Sound { public Vector3 Position; public float Loudness, Since; public string Kind; public GameObject By; }
	internal readonly List<Sound> Recent = new();

	public Noises( Scene scene ) : base( scene ) => Listen( Stage.StartFixedUpdate, -1, Fade, "Noises" );

	/// <summary>Something made a noise.</summary>
	/// <param name="loudness">How far away it can just be heard.</param>
	/// <param name="kind">What it sounds like, such as "footstep", for those who can tell.</param>
	/// <param name="by">Whoever made it. They don't take notice of their own.</param>
	public static void Make( Scene scene, Vector3 position, float loudness, string kind = "", GameObject by = null )
		=> scene.GetSystem<Noises>().Recent.Add( new Sound { Position = position, Loudness = loudness, Kind = kind, By = by } );

	void Fade()
	{
		foreach ( var sound in Recent ) sound.Since += Time.Delta;
		Recent.RemoveAll( s => s.Since > 1.5f );
	}
}

/// <summary>Touch: what's pressing against them on each side, the ground underneath, and knocks.</summary>
public sealed class Skin
{
	const int Sides = 8;

	/// <summary>Tags of things they can tell by touch.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>How wide and tall they are.</summary>
	public float Radius { get; init; } = 16f;
	public float Height { get; init; } = 72f;

	/// <summary>What was touching each side, going left from the front: anything, then each kind.</summary>
	public float[] Felt { get; private set; } = [];

	Vector3 knock, lastVelocity;

	/// <summary>Something hit them, from this direction and this hard. 1 is as hard as it gets.</summary>
	public void Hit( Vector3 from, float strength ) => knock += from.Normal * strength;

	public void Feel( Senses see, Scene scene, Transform body, Vector3 velocity, GameObject self )
	{
		var layers = 1 + Kinds.Length;
		if ( Felt.Length == 0 ) Felt = new float[Sides * layers];
		Array.Clear( Felt );
		var turn = Rotation.FromYaw( body.Rotation.Yaw() );
		var middle = body.Position + Vector3.Up * Height * 0.5f;
		for ( var side = 0; side < Sides; side++ )
		{
			var way = turn * Rotation.FromYaw( side * 360f / Sides ).Forward;
			var hit = scene.Trace.Sphere( Radius * 0.5f, middle, middle + way * (Radius * 0.5f + 6f) ).IgnoreGameObjectHierarchy( self ).Run();
			if ( !hit.Hit ) continue;
			Felt[side * layers] = 1f;
			for ( var k = 0; k < Kinds.Length; k++ )
				if ( hit.GameObject.IsValid() && hit.GameObject.Tags.Has( Kinds[k] ) ) Felt[side * layers + 1 + k] = 1f;
		}
		see.Add( Felt );

		var ground = scene.Trace.Sphere( Radius * 0.5f, body.Position + Vector3.Up * Radius, body.Position + Vector3.Down * 6f ).IgnoreGameObjectHierarchy( self ).Run();
		see.Add( ground.Hit );
		see.Add( ground.Hit ? turn.Inverse * ground.Normal.WithZ( 0f ) : Vector3.Zero );

		// How they're moving, and any sudden change to it, such as walking into something
		see.Add( turn.Inverse * velocity * 0.005f );
		see.Add( turn.Inverse * (velocity - lastVelocity) * 0.005f );
		see.Add( turn.Inverse * knock );
		(lastVelocity, knock) = (velocity, Vector3.Zero);
	}
}
