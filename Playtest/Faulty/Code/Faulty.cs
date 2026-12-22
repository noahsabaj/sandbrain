using System;
using Sandbox;

/// <summary>
/// A small game with things wrong with it on purpose, to check that the playtester finds them all.
/// Each one is marked with a number. Everything's built in code, from this one component.
/// </summary>
public sealed class Faulty : Component
{
	public enum Stage { Exploring, DoorOpen, Escaped, SecretEnding }

	/// <summary>1. Nothing ever sets this to SecretEnding.</summary>
	public Stage State { get; private set; }

	public PlayerController Player { get; private set; }
	GameObject door;

	protected override void OnStart()
	{
		// The hall, with a hole in the floor by the north-east corner. 2. Falling through it never ends
		Block( "Hall floor", -400, -400, 400, 300, -20, 0 );
		Block( "Hall floor", -400, 300, 300, 400, -20, 0 );
		Wall( -420, -420, 420, -400 );
		Wall( -420, 400, 420, 420 );
		Wall( -420, -400, -400, -200 );
		Wall( -420, 200, -400, 400 );
		Wall( 400, -400, 420, -60 );
		Wall( 400, 60, 420, 400 );

		// A door, opened by a button, to the room with the way out. 8. There's a gap in the floor under it.
		// That one was a mistake, and the playtester found it
		door = Block( "Door", 400, -60, 420, 60, 0, 120 );
		Button( "Door button", new Vector3( 380f, 150f, 50f ), Color.Green, () => { State = Stage.DoorOpen; door.Enabled = false; } );
		Block( "Exit room floor", 420, -200, 820, 200, -20, 0 );
		Wall( 420, -220, 840, -200 );
		Wall( 420, 200, 840, 220 );
		Wall( 820, -200, 840, 200 );

		// 3. A pit that's too deep to climb out of
		Block( "Pit floor", -640, -200, -420, 200, -180, -160 );
		Block( "Pit wall", -660, -220, -640, 220, -180, 120 );
		Block( "Pit wall", -640, -220, -420, -200, -180, 120 );
		Block( "Pit wall", -640, 200, -420, 220, -180, 120 );
		Block( "Pit wall", -420, -200, -400, 200, -180, 0 );

		// 4. A room nobody can get into
		Block( "Lost room floor", -200, 480, 200, 760, -20, 0 );
		Block( "Lost room roof", -200, 480, 200, 760, 120, 140 );
		Wall( -220, 460, 220, 480 );
		Wall( -220, 760, 220, 780 );
		Wall( -220, 480, -200, 760 );
		Wall( 200, 480, 220, 760 );

		// 5. A cupboard that a teleporter leaves people stuck inside
		foreach ( var (x, y) in new[] { (-40, 0), (40, 0), (0, -40), (0, 40) } )
			Block( "Cupboard", 1000 + x - 20, 1000 + y - 20, 1000 + x + 20, 1000 + y + 20, 0, 140 );
		Block( "Cupboard floor", 900, 900, 1100, 1100, -20, 0 );

		// 6. A button that breaks, and 7. one that takes the controls away for good
		Button( "Broken button", new Vector3( -380f, -300f, 50f ), Color.Red, () => ((GameObject)null).Name.ToString() );
		Button( "Computer", new Vector3( 0f, -380f, 50f ), Color.Blue, () => Player.UseInputControls = false );

		var go = new GameObject( true, "Player" );
		go.WorldPosition = Vector3.Up * 5f;
		Player = go.AddComponent<PlayerController>();
	}

	protected override void OnFixedUpdate()
	{
		var at = Player.WorldPosition;
		if ( at.x is > 200f and < 250f && at.y is > -350f and < -300f )
			Player.WorldPosition = new Vector3( 1000f, 1000f, 2f );
		if ( State == Stage.DoorOpen && at.x > 750f )
			State = Stage.Escaped;
	}

	void Wall( float x1, float y1, float x2, float y2 ) => Block( "Wall", x1, y1, x2, y2, -20, 120 );

	GameObject Block( string name, float x1, float y1, float x2, float y2, float z1, float z2 )
	{
		var go = new GameObject( GameObject, true, name );
		go.WorldPosition = new Vector3( x1 + x2, y1 + y2, z1 + z2 ) * 0.5f;
		var look = go.AddComponent<ModelRenderer>();
		look.Model = Model.Load( "models/dev/box.vmdl" );
		go.WorldScale = new Vector3( x2 - x1, y2 - y1, z2 - z1 ) / look.Model.Bounds.Size;
		var collider = go.AddComponent<BoxCollider>();
		collider.Scale = look.Model.Bounds.Size;
		collider.Center = look.Model.Bounds.Center;
		collider.Static = true;
		return go;
	}

	void Button( string name, Vector3 where, Color color, Action pressed )
	{
		var go = Block( name, where.x - 12f, where.y - 12f, where.x + 12f, where.y + 12f, where.z - 12f, where.z + 12f );
		go.GetComponent<ModelRenderer>().Tint = color;
		go.AddComponent<FaultyButton>().Pressed = pressed;
	}
}

/// <summary>Something to press.</summary>
public sealed class FaultyButton : Component, Component.IPressable
{
	public Action Pressed;
	public int Presses { get; private set; }

	bool IPressable.Press( IPressable.Event e )
	{
		Presses++;
		Pressed();
		return true;
	}
}
