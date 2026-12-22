using System;
using System.Collections.Generic;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// The buttons the tester is pressing. Games without a window ignore the real ones, so the playtester's
/// copy of the game has every Input.Down, Pressed and Released pointed here instead.
/// </summary>
public static class Keys
{
	sealed class Moment
	{
		public HashSet<string> Now = new( StringComparer.OrdinalIgnoreCase ), Before = new( StringComparer.OrdinalIgnoreCase );
		public void Move()
		{
			(Now, Before) = (Before, Now);
			Now.Clear();
			Now.UnionWith( held );
		}
	}

	static readonly HashSet<string> held = new( StringComparer.OrdinalIgnoreCase );

	// Frames and physics ticks each see a press once, as they do with real buttons
	static readonly Moment frame = new(), tick = new();
	static Moment current = frame;

	internal static void Hold( string button, bool down )
	{
		if ( down ) held.Add( button );
		else held.Remove( button );
	}
	internal static void LetGo() => held.Clear();
	internal static void NextFrame() => (current = frame).Move();
	internal static void NextTick() => (current = tick).Move();

	public static bool Down( string action, bool complainOnMissing = true ) => action is not null && current.Now.Contains( action );
	public static bool Pressed( string action ) => action is not null && current.Now.Contains( action ) && !current.Before.Contains( action );
	public static bool Released( string action ) => action is not null && !current.Now.Contains( action ) && current.Before.Contains( action );

	public static bool KeyboardDown( string key ) => Down( "key:" + key );
	public static bool KeyboardPressed( string key ) => Pressed( "key:" + key );
	public static bool KeyboardReleased( string key ) => Released( "key:" + key );

	public static void SetAction( string action, bool down )
	{
		if ( down ) current.Now.Add( action );
		else current.Now.Remove( action );
	}
	public static void Clear( string action ) => current.Now.Remove( action );
	public static void ReleaseAction( string action )
	{
		foreach ( var moment in new[] { frame, tick } ) { moment.Now.Remove( action ); moment.Before.Remove( action ); }
	}
	public static void ClearActions() { current.Now.Clear(); current.Before.Clear(); }
	public static void ReleaseActions() { frame.Now.Clear(); frame.Before.Clear(); tick.Now.Clear(); tick.Before.Clear(); }
}
