using System;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Plays any game with the same buttons a person has, to see what's there and what can happen. It mixes finding its way with trying things.
/// </summary>
internal sealed class Explorer( Play p )
{
	/// <summary>Things it can do whatever the game. After these come the game's own buttons.</summary>
	enum Do { Go, Run, Jump, GoLeft, GoRight, GoBack, Wander, LookAbout, Flee, Approach, Repeat, Wait, Buttons }

	/// <summary>How often it does each of them.</summary>
	readonly float[] habits = [.. Enumerable.Range( 0, (int)Do.Buttons ).Select( n => (Do)n switch { Do.Go => 0.42f, Do.Run => 0.16f, Do.Jump => 0.05f, Do.Wander => 0.04f, _ => 0.015f } ), .. p.Settings.Buttons.Select( _ => 0.15f / p.Settings.Buttons.Length )];

	/// <summary>Do the next thing, for about a quarter of a second.</summary>
	public void Act()
	{
		var what = (Do)(p.Settings.Mode == "random" ? Game.Random.Int( 0, habits.Length - 1 ) : Usual());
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

	int Usual()
	{
		var random = Game.Random.Float() * habits.Sum();
		for ( var i = 0; i < habits.Length; i++ )
			if ( (random -= habits[i]) <= 0f ) return i;
		return 0;
	}
}
