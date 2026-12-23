using System;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>One play of the game, from a fresh start, and everything that went wrong in it.</summary>
internal sealed class Play
{
	public sealed class Other { public GameObject Who; public Vector3 Position, Velocity; }

	public readonly Scene Scene;
	public readonly TesterSettings Settings;
	readonly Facts facts;
	readonly Playtest test;
	Explorer explorer;

	public GameObject Player { get; private set; }
	public float Time { get; private set; }
	public bool Over { get; private set; }
	public readonly List<Problem> Problems = new();
	public readonly Dictionary<string, float> Happened = new();
	public readonly Dictionary<Ground.Spot, float> Been = new();
	public int Falls { get; private set; }

	/// <summary>What was already so when it started, and the spot it finished in.</summary>
	public string[] Began { get; private set; } = [];
	public int Finish => spot?.Number ?? -1;

	// What the player's body is doing
	public Vector3 Position { get; private set; }
	public Vector3 Velocity { get; private set; }
	public bool OnGround { get; private set; }
	public float StillFor { get; private set; }
	public float SinceNews { get; private set; }
	public float Height => controller.IsValid() ? controller.BodyHeight : 72f;
	public bool Hovering => controller.IsValid() && controller.Hovered.IsValid();
	public readonly List<Other> Others = new();

	// What it wants to do. Directions are in the world, and turned into the game's own controls below
	public Vector3 Moving;
	public bool Running;
	public Angles Facing;

	PlayerController controller;
	string runButton, duckButton, useButton;
	bool runsAlready;
	Ground.Spot spot, target;
	readonly List<Ground.Spot> path = new();
	int along;
	float targetSince, waypointSince, untilWatch, lookedAt;
	Component thing;
	readonly HashSet<GameObject> triedThings = new();
	readonly Dictionary<GameObject, Other> tracked = new();
	readonly HashSet<string> now = new(), had = new();
	readonly List<(float Time, Vector3 Position)> trail = new();
	(string Button, float Until, bool Still) pressing;
	string lastPressed;
	float lastPressedAt = -10f, sinceWantedToMove;

	public Play( Playtest test, Scene scene )
	{
		(this.test, Scene, Settings, facts) = (test, scene, test.Options, test.Facts);
		Arrive( scene );
	}

	void Arrive( Scene scene )
	{
		var go = new GameObject( true, "s&brain tester" );
		explorer = go.AddComponent<Explorer>();
		explorer.Play = this;
	}

	/// <summary>
	/// The game has loaded another scene. This play was about the one it started in, so it ends here, unless that one was only there to
	/// load the real thing.
	/// </summary>
	void Leave()
	{
		if ( Player is null ) { Arrive( Scene ); return; }
		var to = Scene.Source?.ResourcePath ?? Scene.Name;
		facts.Seen[PlaySent.WentTo + to] = facts.Seen.GetValueOrDefault( PlaySent.WentTo + to ) + 1;
		Happened[PlaySent.WentTo + to] = Time;
		if ( lastUsed is not null && Time - lastUsedAt < 10f ) test.WaysOut.Add( lastUsed );
		End();
	}

	// Everything's worth trying once in each play, apart from what's known to lead away from here. Only a few plays go that way again
	readonly bool leaves = Game.Random.Float() < 0.1f;
	string lastUsed;
	float lastUsedAt;
	static string NameOf( GameObject go ) => $"{go.Name} {go.WorldPosition.SnapToGrid( 16f )}";

	/// <summary>How far it's willing to go for something new. If every play had a good look round the start first, nobody would see the far side of a big level.</summary>
	readonly float reach = Game.Random.Float() < 0.5f ? 1f : 10f;

	Ground ground => test.Ground;

	/// <summary>Whether there's a decision to make. Not while holding a button down or getting unstuck.</summary>
	public bool Free => Player.IsValid() && ground is not null && escape is null && errands.Count == 0 && !(pressing.Still && Time < pressing.Until);

	// --- The player ---

	bool FindPlayer()
	{
		if ( Player.IsValid() && (!controller.IsValid() || controller.Active) )
			return true;
		int Score( GameObject go )
		{
			var score = 0;
			if ( go.Components.Get<PlayerController>() is { } c ) score += c.UseInputControls ? 20 : 10;
			if ( go.Components.Get<CharacterController>() is not null ) score += 10;
			foreach ( var part in go.Components.GetAll<Component>() )
			{
				var name = part.GetType().Name;
				if ( Settings.Player == name || Settings.Player == go.Name ) score += 100;
				if ( facts.IsTheGames( part.GetType() ) && name.Contains( "Player", StringComparison.OrdinalIgnoreCase ) ) score += 2;
				if ( Settings.Readers.Contains( name ) && go.Components.Get<Collider>() is not null ) score += 3;
			}
			return score;
		}
		var best = Scene.GetAllObjects( true ).Select( go => (go, Score( go )) ).Where( x => x.Item2 >= 2 ).OrderByDescending( x => x.Item2 ).FirstOrDefault().go;
		if ( best is null )
			return false;
		Player = best;
		var found = best.Components.Get<PlayerController>();
		if ( found.IsValid() && found != controller )
		{
			// It reads the real buttons, which do nothing without a window, so those are pressed for it in Tick
			controller = found;
			(runButton, duckButton, useButton, runsAlready) = (found.AltMoveButton, found.DuckButton, found.UseButton, found.RunByDefault);
			(found.DuckButton, found.UseButton) = ("", "");
			Facing = found.EyeAngles;
		}
		return true;
	}

	Angles ActualFacing => controller.IsValid() ? controller.EyeAngles : Scene.Camera.IsValid() ? Scene.Camera.WorldRotation.Angles() : default;

	// Most games move you the way you're looking. Seen from above, up is usually just up
	float agreesWithView = 0.5f, agreesWithWorld;
	bool MovesByView => (controller.IsValid() && controller.UseInputControls) || agreesWithView >= agreesWithWorld;

	/// <summary>Called before each frame's updates.</summary>
	public void Frame( float delta )
	{
		if ( !Player.IsValid() ) return;
		var actual = ActualFacing;
		var most = 900f * delta;
		var turn = new Angles( (Facing.pitch - actual.pitch).Clamp( -most, most ), Angles.NormalizeAngle( Facing.yaw - actual.yaw ).Clamp( -most, most ), 0f );
		Input.AnalogLook = controller.IsValid() && controller.LookSensitivity > 0.01f ? turn * (1f / controller.LookSensitivity) : turn;
		Input.MouseDelta = new Vector2( -turn.yaw, turn.pitch ) * 10f;
		SetMove();

		if ( !controller.IsValid() || !controller.UseInputControls || !controller.UseLookControls || !controller.EnablePressing )
			return;
		if ( Keys.Pressed( useButton ) )
			controller.StartPressing( controller.Hovered );
		else if ( controller.Pressed is { } pressed && pressed.IsValid() && (!Keys.Down( useButton ) || (pressed is Component.IPressable p && !p.Pressing( new Component.IPressable.Event( controller, controller.EyeTransform.ForwardRay ) ))) )
			controller.StopPressing();
	}

	/// <summary>Called before each physics tick.</summary>
	public void Tick()
	{
		if ( !Player.IsValid() ) return;
		SetMove();
		if ( !controller.IsValid() || !controller.UseInputControls )
			return;
		controller.RunByDefault = runsAlready != Keys.Down( runButton );
		controller.UpdateDucking( Keys.Down( duckButton ) );
		if ( Keys.Pressed( "Jump" ) && controller.IsOnGround && controller.JumpSpeed > 0f )
			controller.Jump( Vector3.Up * controller.JumpSpeed );
	}

	void SetMove()
	{
		var still = pressing.Still && Time < pressing.Until;
		var move = still ? Vector3.Zero : MovesByView ? Rotation.FromYaw( -ActualFacing.yaw ) * Moving : Moving;
		Input.AnalogMove = move;
		Keys.Hold( "Forward", move.x > 0.4f );
		Keys.Hold( "Backward", move.x < -0.4f );
		Keys.Hold( "Left", move.y > 0.4f );
		Keys.Hold( "Right", move.y < -0.4f );
		if ( runButton is not null ) Keys.Hold( runButton, Running || pressing.Button == runButton );
		else Keys.Hold( "Run", Running || pressing.Button == "Run" );
	}

	/// <summary>Walk this way, and look where it's going.</summary>
	public void Head( Vector3 direction )
	{
		Moving = direction;
		if ( direction.Length > 0.1f )
			Facing = new Angles( 0f, direction.EulerAngles.yaw, 0f );
	}

	/// <summary>Press a button, for as long as that button seems to need.</summary>
	public void Press( string button )
	{
		var about = Settings.Buttons.FirstOrDefault( b => b.Name.Equals( button, StringComparison.OrdinalIgnoreCase ) );
		if ( about is null )
			return;
		if ( pressing.Button is not null ) Keys.Hold( pressing.Button, false );
		pressing = (about.Name, Time + (about.Hold ? 1.6f : 0.08f), !about.WhileMoving);
		if ( pressing.Still ) Moving = Vector3.Zero;
		Keys.Hold( about.Name, true );
		(lastPressed, lastPressedAt) = (about.Name, Time);
	}

	// --- Finding its way ---

	public Vector3 Waypoint => along < path.Count ? path[along].Position : Position;
	public Vector3 TargetPosition => target?.Position ?? Position;

	/// <summary>Buttons to press here before going on: a prompt to answer, or something to try on arriving.</summary>
	readonly Queue<string> errands = new();

	void RunErrands()
	{
		if ( errands.Count == 0 || escape is not null || Time <= pressing.Until ) return;
		Moving = Vector3.Zero;
		if ( thing.IsValid() ) LookAt( Middle( thing.GameObject ) );
		if ( Time <= lookedAt ) return;
		Press( errands.Dequeue() );
		lookedAt = Time + 0.3f;
	}

	/// <summary>The button that made something happen at this spot before.</summary>
	public string LeadHere => spot?.Leads.OrderByDescending( l => facts.Surprise( l.Key ) ).Select( l => l.Value ).FirstOrDefault();

	/// <summary>Which way to go next, choosing somewhere new to go if it needs to.</summary>
	public Vector3 Guide()
	{
		if ( spot is null )
			return Rotation.FromYaw( Game.Random.Float( 360f ) ).Forward;
		if ( target is null || Time - targetSince > 8f + target.Far / 60f )
			ChooseTarget();
		if ( target == spot )
		{
			target.Arrivals++;
			Arrive();
			target = null;
			return Vector3.Zero;
		}

		// Move on to the next spot once it's reached this one, or any after it
		for ( var i = Math.Min( along + 4, path.Count - 1 ); i >= along; i-- )
			if ( path[i] == spot ) { along = i + 1; waypointSince = Time; break; }
		if ( Time - waypointSince > 2.5f )
		{
			// This way isn't working
			if ( along > 0 && along < path.Count && path[along - 1].Ways.FirstOrDefault( w => w.To == path[along] ) is { } way )
				way.Failures++;
			if ( target is not null ) Plan( target );
		}

		// With nowhere to go they still try to get out, or nobody would notice that they're trapped
		if ( along >= path.Count )
			return target is null ? Rotation.FromYaw( Game.Random.Float( 360f ) ).Forward : Vector3.Zero;
		if ( along > 0 && OnGround && path[along - 1].Ways.FirstOrDefault( w => w.To == path[along] )?.Jump == true )
			Press( "Jump" );
		return (path[along].Position - Position).WithZ( 0f ).Normal;
	}

	void Plan( Ground.Spot to )
	{
		ground.Measure( spot );
		waypointSince = Time;
		if ( to.Far == float.MaxValue ) { target.Tries++; target = null; path.Clear(); return; }
		Ground.PathTo( to, path );
		along = 1;
	}

	void ChooseTarget()
	{
		ground.Measure( spot );
		if ( target is not null ) target.Tries++;
		(target, thing) = (null, null);
		errands.Clear();
		var best = 0f;

		// Things to press come first, the first time
		foreach ( var c in Scene.GetAllComponents<Component>() )
			if ( c is Component.IPressable && c.Active && c.GameObject != Player && !triedThings.Contains( c.GameObject ) && (leaves || !test.WaysOut.Contains( NameOf( c.GameObject ) )) && ground.Near( c.WorldPosition, 100f ) is { Far: < float.MaxValue } beside )
			{
				var worth = 3f / (1f + beside.Far / (600f * reach)) * Game.Random.Float( 0.3f, 1f );
				if ( worth > best ) (best, target, thing) = (worth, beside, c);
			}

		for ( var i = 0; i < 24; i++ )
		{
			var s = ground.Spots[Game.Random.Int( 0, ground.Spots.Count - 1 )];
			if ( s.Far == float.MaxValue || s == spot ) continue;
			var worth = 1f / (1f + s.Visits + s.Tries * 0.5f) + s.Leads.Keys.Sum( facts.Surprise ) * 0.7f;
			if ( Been.ContainsKey( s ) ) worth *= 0.2f;
			worth *= Game.Random.Float( 0.5f, 1f ) / (1f + s.Far / (1500f * reach));
			if ( worth > best ) (best, target, thing) = (worth, s, null);
		}
		targetSince = Time;
		if ( target is null ) return;
		waypointSince = Time;
		Ground.PathTo( target, path );
		along = 1;
	}

	void Arrive()
	{
		if ( thing.IsValid() )
		{
			triedThings.Add( thing.GameObject );
			(lastUsed, lastUsedAt) = (NameOf( thing.GameObject ), Time);
			errands.Enqueue( useButton ?? "use" );
			LookAt( Middle( thing.GameObject ) );
		}
		else if ( spot.Leads.Count > 0 && LeadHere is { } button )
			errands.Enqueue( button );
		else if ( Settings.Buttons.Length > 0 && Game.Random.Float() < 0.25f )
			errands.Enqueue( Settings.Buttons[Game.Random.Int( 0, Settings.Buttons.Length - 1 )].Name );
		lookedAt = Time + 0.3f;
	}

	void LookAt( Vector3 where )
	{
		var eye = controller.IsValid() ? controller.EyePosition : Position + Vector3.Up * Height * 0.9f;
		Facing = (where - eye).EulerAngles.WithRoll( 0f );
		Facing.pitch = Angles.NormalizeAngle( Facing.pitch );
	}

	static Vector3 Middle( GameObject go ) => go.Components.Get<Collider>( FindMode.EnabledInSelfAndDescendants ) is { } c ? c.FindClosestPoint( go.GetBounds().Center ) : go.GetBounds().Center;

	// --- Watching what happens ---

	const float WatchEvery = 0.2f;

	/// <summary>Called after each frame.</summary>
	public void After( float delta )
	{
		Time += delta;
		if ( !explorer.IsValid() )
		{
			Leave();
			return;
		}
		if ( pressing.Button is not null && Time >= pressing.Until )
		{
			Keys.Hold( pressing.Button, false );
			pressing = default;
		}
		if ( Time > Settings.Seconds ) { End(); return; }
		RunErrands();
		untilWatch -= delta;
		if ( untilWatch > 0f ) return;
		untilWatch += WatchEvery;

		if ( !FindPlayer() )
		{
			if ( Time > 20f && Happened.Count == 0 ) { Fault( "No player", null ); End(); }
			return;
		}
		Move();
		WatchFacts();
		WatchOthers();
		if ( ground is null || Time < 1f ) return;
		if ( Time > recheckAt )
		{
			(recheckAt, checkedAt) = (float.MaxValue, Time);
			ground.LookAgain( Scene, Position );
		}
		WatchFalling();
		WatchStuck();
	}

	float recheckAt = float.MaxValue, checkedAt = -10f;

	void Move()
	{
		var before = Position;
		Position = Player.WorldPosition;
		Velocity = (Position - before) / WatchEvery;
		OnGround = controller.IsValid() ? controller.IsOnGround : MathF.Abs( Velocity.z ) < 5f;
		StillFor = Velocity.Length < 15f ? StillFor + WatchEvery : 0f;
		if ( Time - (trail.Count > 0 ? trail[^1].Time : -1f) >= 0.5f )
			trail.Add( (Time, Position) );

		var flat = Velocity.WithZ( 0f );
		if ( flat.Length > 40f && Input.AnalogMove.Length > 0.5f )
		{
			var asked = Input.AnalogMove.WithZ( 0f ).Normal;
			agreesWithView = agreesWithView.LerpTo( flat.Normal.Dot( Rotation.FromYaw( ActualFacing.yaw ) * asked ), 0.1f );
			agreesWithWorld = agreesWithWorld.LerpTo( flat.Normal.Dot( asked ), 0.1f );
		}

		// Give the game a moment to build itself before looking round it
		if ( Time < 0.6f || !OnGround ) return;
		test.Survey( Scene, Position, controller );
		if ( ground.At( Position ) is not { } here )
		{
			// A little off the grid is fine. Somewhere new, such as past a door that's opened, isn't on the map yet
			here = ground.Near( Position, 30f );
			if ( here is null || here.Position.Distance( Position ) > Ground.Cell * 1.5f )
				here = ground.Explore( Scene, Position );
		}
		spot = here;
		if ( !Been.TryGetValue( here, out var seconds ) )
		{
			here.Visits++;
			explorer.Good( 0.3f / MathF.Sqrt( here.Visits ) );
		}
		Been[here] = seconds + WatchEvery;
	}

	void WatchFacts()
	{
		SinceNews += WatchEvery;
		facts.Look( Scene, now );
		ReadPrompts();
		var first = had.Count == 0;
		if ( first ) Began = now.ToArray();
		foreach ( var fact in now )
		{
			if ( !had.Add( fact ) || first ) continue;
			var surprise = facts.Surprise( fact );
			explorer.Good( surprise * 2f );
			facts.Seen[fact] = facts.Seen.GetValueOrDefault( fact ) + 1;
			Happened[fact] = Time;
			if ( surprise > 0.05f ) SinceNews = 0f;
			// Something may have opened
			if ( surprise > 0.1f ) recheckAt = MathF.Max( Time + 1f, checkedAt + 10f );
			if ( spot is not null && lastPressed is not null && Time - lastPressedAt < 2f )
				spot.Leads[fact] = lastPressed;
		}
	}

	HashSet<string> showing = new();

	/// <summary>
	/// If words like "Hold E to open" have just come up, do what they say. Always the first time, and less often
	/// once it's an old story.
	/// </summary>
	void ReadPrompts()
	{
		var words = new HashSet<string>();
		foreach ( var fact in now )
		{
			var at = fact.IndexOf( " = \"" );
			if ( at < 0 || AskedFor( fact[(at + 4)..^1] ) is not { } button ) continue;
			words.Add( fact );
			if ( showing.Contains( fact ) || errands.Count > 0 || !Free ) continue;
			var times = test.Answered.GetValueOrDefault( fact );
			if ( Game.Random.Float() > MathF.Max( 0.3f, 1f / MathF.Sqrt( 1f + times ) ) ) continue;
			test.Answered[fact] = times + 1;
			errands.Enqueue( button );
			thing = null;
			// Reading takes a moment, and it has to have stopped walking
			lookedAt = Time + 0.25f;
		}
		showing = words;
	}

	static readonly string[] verbs = ["hold", "press", "tap", "hit"];

	/// <summary>The button some words ask for, or null. "E  Hide" and "Press [E] to hide" are both Use, if that's its key.</summary>
	string AskedFor( string text )
	{
		var words = text.Split( ' ', StringSplitOptions.RemoveEmptyEntries );
		for ( var i = 0; i < words.Length; i++ )
		{
			if ( i > 0 && !verbs.Contains( words[i - 1].ToLower() ) ) continue;
			var word = words[i].Trim( '[', ']', '(', ')', ':', '.', ',' );
			foreach ( var b in Settings.Buttons )
				if ( b.Key is { Length: > 0 } key && (key.Length == 1 ? word == key.ToUpper() : word.Equals( key, StringComparison.OrdinalIgnoreCase )) )
					return b.Name;
		}
		return null;
	}

	void WatchOthers()
	{
		foreach ( var c in Scene.GetAllComponents<Component>() )
		{
			var go = c.GameObject;
			if ( go == Player || go.IsAncestor( Player ) || Player.IsAncestor( go ) || !facts.IsTheGames( c.GetType() ) || go == explorer.GameObject ) continue;
			if ( !tracked.TryGetValue( go, out var other ) ) { tracked[go] = new Other { Who = go, Position = go.WorldPosition }; continue; }
			if ( other.Position == go.WorldPosition ) continue;
			other.Velocity = (go.WorldPosition - other.Position) / WatchEvery;
			other.Position = go.WorldPosition;
			if ( !Others.Contains( other ) ) Others.Add( other );
		}
		Others.RemoveAll( o => !o.Who.IsValid() );
		Others.Sort( ( a, b ) => a.Position.DistanceSquared( Position ).CompareTo( b.Position.DistanceSquared( Position ) ) );
	}

	// --- Faults ---

	Vector3 lastGround, fellAt;
	float fallingFor;

	void WatchFalling()
	{
		if ( OnGround || Velocity.z > -100f )
		{
			if ( fallingFor > 2.5f ) Falls++;
			fallingFor = 0f;
			if ( OnGround ) lastGround = Position;
			return;
		}
		// Just past the edge says more about the hole than the last safe step does
		if ( fallingFor == 0f ) fellAt = Position.WithZ( lastGround.z );
		fallingFor += WatchEvery;
		if ( fallingFor < 12f ) return;
		Fault( "Fell out of the world", fellAt );
		End();
	}

	/// <summary>Trying everything to get out of somewhere.</summary>
	sealed class Escape { public float Began; public Vector3 From; public int News; }
	Escape escape;
	readonly Queue<(Vector3 Position, bool Trying)> lately = new();

	void WatchStuck()
	{
		if ( escape is null )
		{
			lately.Enqueue( (Position, Moving.Length > 0.1f) );
			if ( lately.Count <= 40 ) return;
			lately.Dequeue();
			var (from, _) = lately.Peek();
			if ( lately.Count( l => l.Trying ) < 16 || lately.Any( l => l.Position.Distance( from ) > 40f ) ) return;
			escape = new Escape { Began = Time, From = Position, News = Happened.Count };
			pressing = default;
			Keys.LetGo();
		}

		var trying = Time - escape.Began;
		if ( Position.Distance( escape.From ) > 48f )
		{
			// Out. It was only being clumsy, or waiting for the game
			escape = null;
			lately.Clear();
			target = null;
			return;
		}

		// Every direction, jumping half the time, with a go at each button in between
		Moving = Rotation.FromYaw( MathF.Floor( trying / 0.8f ) * 45f ).Forward;
		if ( trying % 1.6f < WatchEvery ) Press( "Jump" );
		else if ( trying > 7f && Settings.Buttons.Length > 0 && trying % 0.8f < WatchEvery )
			Press( Settings.Buttons[(int)(trying / 0.8f) % Settings.Buttons.Length].Name );

		var patience = Happened.Count > escape.News ? 60f : 35f;
		if ( trying < patience ) return;
		Fault( Boxed() && (!controller.IsValid() || controller.UseInputControls) ? "Stuck in place" : "Controls do nothing", Position );
		End();
	}

	/// <summary>Whether it's walls that are keeping it here.</summary>
	bool Boxed()
	{
		for ( var i = 0; i < 8; i++ )
		{
			var from = Position + Vector3.Up * 20f;
			var radius = (controller.IsValid() ? controller.BodyRadius : 16f) * 0.8f;
			var tr = Scene.Trace.Box( new BBox( new Vector3( -radius, -radius, 0f ), new Vector3( radius, radius, Height - 24f ) ), from, from + Rotation.FromYaw( i * 45f ).Forward * 40f ).IgnoreGameObjectHierarchy( Player ).Run();
			if ( !tr.Hit && !tr.StartedSolid ) return false;
		}
		return true;
	}

	static float[] Three( Vector3 v ) => [MathF.Round( v.x ), MathF.Round( v.y ), MathF.Round( v.z )];

	void Fault( string kind, Vector3? where ) => Problems.Add( new Problem
	{
		Kind = kind,
		Time = Time,
		Where = where is { } w ? Three( w ) : null,
		State = now.Where( f => !f.Contains( " count = " ) ).ToArray(),
		Trail = trail.TakeLast( 40 ).Select( t => Three( t.Position ) ).ToArray()
	} );

	void End()
	{
		if ( Over ) return;
		Over = true;
		Keys.LetGo();
		Input.AnalogMove = default;
		if ( explorer.IsValid() ) explorer.Finished();
	}
}
