using System;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Plays any game with the same buttons a person has, to see what's there and what can happen. Usually it
/// just mixes finding its way with trying things. It can learn as it goes instead, and then it's pleased by
/// reaching places and causing things that few of its plays have before.
/// </summary>
internal sealed class Explorer : LearnedPlayer
{
	/// <summary>Things it can do whatever the game. After these come the game's own buttons.</summary>
	enum Do { Go, Run, Jump, GoLeft, GoRight, GoBack, Wander, LookAbout, Flee, Approach, Repeat, Wait, Buttons }

	public Play Play;

	internal override bool IsTester => true;
	public override string BrainName => "Tester";
	public override float ThinkEvery => 0.25f;
	public override float Patience => 0.99f;

	bool Learns => Play.Settings.Mode is "learned" or "curious";
	bool Curious => Play.Settings.Mode == "curious";
	public override int Memory => Curious ? 32 : 0;
	public override bool LooksAhead => Curious;
	public override float Curiosity => Curious ? 0.1f : 0f;
	public override int[] Choices => [(int)Do.Buttons + Play.Settings.Buttons.Length];
	protected override bool Playing => Play is not null && Play.Free;

	public override float[] Habits
	{
		get
		{
			var habits = new float[Choices[0]];
			Array.Fill( habits, 0.015f );
			habits[(int)Do.Go] = 0.42f;
			habits[(int)Do.Run] = 0.16f;
			habits[(int)Do.Jump] = 0.05f;
			habits[(int)Do.Wander] = 0.04f;
			for ( var b = 0; b < Play.Settings.Buttons.Length; b++ )
				habits[(int)Do.Buttons + b] = 0.15f / Play.Settings.Buttons.Length;
			return habits;
		}
	}

	public void Good( float amount ) => Reward( amount );
	public void Finished() => RoundOver();

	protected override void Look( Senses see )
	{
		var p = Play;
		if ( !Learns ) { see.Add( 0f ); return; }
		var view = Rotation.FromYaw( p.Facing.yaw );
		Vector3 Seen( Vector3 world ) => view.Inverse * world;

		see.Add( Seen( p.Velocity ) );
		see.Add( p.OnGround );
		see.Add( p.Facing.pitch );
		see.Add( MathF.Min( p.StillFor, 10f ) );
		see.Add( MathF.Min( p.SinceNews, 60f ) );
		see.Add( p.Time / p.Settings.Seconds );

		// What's in the way
		for ( var i = 0; i < 8; i++ )
		{
			var way = view * Rotation.FromYaw( i * 45f ).Forward;
			foreach ( var height in new[] { 12f, p.Height * 0.8f } )
				see.Add( p.Scene.Trace.Ray( p.Position + Vector3.Up * height, p.Position + Vector3.Up * height + way * 250f ).IgnoreGameObjectHierarchy( p.Player ).Run().Distance );
		}

		// Where it's off to
		var next = p.Waypoint - p.Position;
		see.Add( Seen( next.Normal ) );
		see.Add( next.Length );
		see.Add( Seen( p.TargetPosition - p.Position ) * 0.01f );
		see.Add( p.Hovering );

		// Who's about
		foreach ( var other in p.Others.Take( 2 ).Concat( Enumerable.Repeat<Play.Other>( null, 2 ) ).Take( 2 ) )
		{
			see.Add( other is not null );
			see.Add( other is null ? 2000f : other.Position.Distance( p.Position ) );
			see.Add( other is null ? Vector3.Zero : Seen( (other.Position - p.Position).Normal ) );
			see.Add( other is null ? Vector3.Zero : Seen( other.Velocity ) );
		}

		// Whether anything has ever happened here, and with which button
		var lead = p.LeadHere;
		see.Add( lead is not null );
		foreach ( var b in p.Settings.Buttons ) see.Add( lead == b.Name );
	}

	protected override void Act( ReadOnlySpan<byte> chosen )
	{
		var p = Play;
		var what = (Do)(Learns ? chosen[0] : p.Settings.Mode == "random" ? Game.Random.Int( 0, Choices[0] - 1 ) : Usual());
		p.Moving = Vector3.Zero;
		p.Running = false;
		var ahead = p.Guide();
		var enemy = p.Others.FirstOrDefault();
		switch ( what )
		{
			case Do.Go: p.Head( ahead ); break;
			case Do.Run: p.Head( ahead ); p.Running = true; break;
			case Do.Jump: p.Head( ahead ); p.Press( "Jump" ); break;
			case Do.GoLeft: p.Moving = Rotation.FromYaw( 90f ) * ahead; break;
			case Do.GoRight: p.Moving = Rotation.FromYaw( -90f ) * ahead; break;
			case Do.GoBack: p.Moving = -ahead; break;
			case Do.Wander: p.Head( Rotation.FromYaw( Game.Random.Float( 360f ) ).Forward ); break;
			case Do.LookAbout: p.Facing = new Angles( Game.Random.Float( -40f, 50f ), p.Facing.yaw + Game.Random.Float( -120f, 120f ), 0f ); break;
			case Do.Flee when enemy is not null: p.Head( (p.Position - enemy.Position).WithZ( 0f ).Normal ); p.Running = true; break;
			case Do.Approach when enemy is not null: p.Head( (enemy.Position - p.Position).WithZ( 0f ).Normal ); break;
			case Do.Repeat: p.Press( p.LeadHere ); break;
			case >= Do.Buttons: p.Press( p.Settings.Buttons[what - Do.Buttons].Name ); break;
		}
	}

	float[] habits;

	int Usual()
	{
		habits ??= Habits;
		var random = Game.Random.Float() * habits.Sum();
		for ( var i = 0; i < habits.Length; i++ )
			if ( (random -= habits[i]) <= 0f ) return i;
		return 0;
	}
}
