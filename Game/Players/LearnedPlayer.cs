using System;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Somebody a neural network plays as: a bot, a monster, a car, or a tester for your game. Say what
/// they can see, what they can do, and what's good, and that's everything training needs. The same
/// component plays in the finished game and learns in it, because it practises in the real game.
/// </summary>
public abstract class LearnedPlayer : Component
{
	/// <summary>What's decided at once, and how many options there are for each, such as [("direction", 5), ("jump", 2)].</summary>
	public abstract Parts Choices { get; }

	/// <summary>
	/// Add everything they can see, always in the same order and the same amount. Say what each thing is, as in see.Add( "coin", place ), and
	/// if you change what they see you'll be told what's different from what they were taught.
	/// </summary>
	protected abstract void Look( Senses see );

	/// <summary>Do what was decided. One option from each of <see cref="Choices"/>.</summary>
	protected abstract void Act( ReadOnlySpan<byte> chosen );

	/// <summary>Whether there's anything to decide right now. Not while they're dead or waiting, for example.</summary>
	protected virtual bool Playing => true;

	/// <summary>Seconds between decisions.</summary>
	public virtual float ThinkEvery => 0.1f;

	/// <summary>How big their network is: see <see cref="Kind.Hidden"/>.</summary>
	public virtual int[] Hidden => [64, 64];

	/// <summary>
	/// How much they remember for as long as a round lasts: see <see cref="Kind.Memory"/>. With 0 they only ever react to what's in front of them. Somebody who
	/// can only see what's in front of their eyes needs some.
	/// </summary>
	public virtual int Memory => 0;

	/// <summary>
	/// How many pages of notes they keep, for facts that change: which rooms are empty, who has the key. It's better than
	/// <see cref="Memory"/> at replacing one thing it knows without losing the others. They can have both. 4 is plenty.
	/// </summary>
	public virtual int Notes => 0;

	/// <summary>Some other way for them to think, described step by step. If there isn't one, it's layers of <see cref="Hidden"/>, with that <see cref="Memory"/> and those <see cref="Notes"/>.</summary>
	public virtual Plan Thinks( int sees, int decides ) => null;

	/// <summary>How far ahead they care, per decision. 0.99 is about 100 decisions.</summary>
	public virtual float Patience => 0.99f;

	/// <summary>How likely each option is before they've learned anything, group after group. Equal if it's null.</summary>
	public virtual float[] Habits => null;

	/// <summary>Players with the same name share a network. The component's own name, unless you change it.</summary>
	public virtual string BrainName => GetType().Name;

	/// <summary>The version of the game's rules. Change it when they've changed so much that everybody has to be trained again.</summary>
	public virtual string Rules => "";

	/// <summary>1 plays as well as it can. Lower makes worse choices more often. Always 1 in practice.</summary>
	[Property, Range( 0f, 1f )] public float Skill { get; set; } = 1f;

	/// <summary>Whether it has a trained network, or is practising to get one.</summary>
	public bool HasBrain => Practice.IsOn || Brains.Find( BrainName ) is not null;

	readonly Senses senses = new();
	Record record;

	/// <summary>What they saw the first time and what they decide, and what the network they last thought with was taught to see.</summary>
	Parts sees, decides, taught;
	int[] Options => (decides ??= Choices).Lengths;
	byte[] chosen;

	/// <summary>What's on their mind. A new round starts with a new one, so nothing's left over from the last.</summary>
	Thinker thinker;

	/// <summary>Something good happened, or something bad if it's below zero. Only matters to those who are learning.</summary>
	protected void Reward( float amount ) => record?.Reward( amount );

	/// <summary>Their round has ended, so nothing after this is their doing. They forget everything they were remembering.</summary>
	protected void RoundOver()
	{
		record?.RoundOver();
		(thinker, deciding) = (null, false);
	}

	/// <summary>Lose everything they were remembering.</summary>
	protected void Forget()
	{
		record?.Forget();
		thinker = null;
	}

	/// <summary>Keep track of a number, such as how long they lasted. The trainer shows you the average.</summary>
	protected void Note( string name, float value ) => record?.Note( name, value );

	/// <summary>
	/// How far they are through the time between two thoughts, or -1 before the first. Players who share a network think at the same
	/// moment, four at a time, because that takes half as long. The others think at other moments, so that it isn't all in one frame.
	/// </summary>
	float clock = -1f;
	bool owed, skip;

	internal void Join( List<LearnedPlayer> players )
	{
		if ( clock >= 0f ) return;
		var alike = players.Where( p => p.clock >= 0f && p.BrainName == BrainName && p.ThinkEvery == ThinkEvery ).ToArray();
		clock = alike.Length % 4 > 0 ? alike[^1].clock : Game.Random.Float( 0f, ThinkEvery );
	}

	/// <summary>Whether it's time to think. Somebody who couldn't play when their turn came gets it as soon as they can, and is back in step after that.</summary>
	internal bool IsDue( float delta )
	{
		var late = owed;
		clock += delta;
		if ( clock >= ThinkEvery - 0.0001f )
		{
			clock = MathF.Min( clock - ThinkEvery, ThinkEvery );
			(owed, skip) = (owed || !skip, false);
		}
		if ( !owed ) return false;
		owed = false;
		if ( !Playing )
		{
			owed = true;
			return false;
		}
		skip = late && clock > ThinkEvery * 0.5f;
		return true;
	}

	float complained = -1000f;

	/// <summary>Something went wrong in this player's own code. The others carry on without them.</summary>
	internal void Fail( Exception e )
	{
		deciding = false;
		if ( RealTime.Now - complained < 5f ) return;
		complained = RealTime.Now;
		Log.Error( e );
	}

	/// <summary>Whoever's about to think for them, or null if nobody is.</summary>
	internal Thinker Thinking => deciding ? thinker : null;
	bool deciding;

	/// <summary>Take in what's around them, ready to think about it.</summary>
	internal void Sense()
	{
		senses.Clear();
		using ( new Practice.Timed( Practice.Part.Senses ) ) Look( senses );
		Practice.Decisions++;
		chosen ??= new byte[Options.Length];
		senses.MustBe( ref sees, BrainName );
		deciding = false;

		if ( Practice.IsOn )
		{
			record ??= Practice.Join( this, sees, decides );
			thinker = record.Begin( senses, chosen );
			deciding = true;
			if ( thinker is not null ) senses.CopyTo( thinker.Input );
			return;
		}

		var brain = Brains.Find( BrainName );
		if ( brain is null ) return;

		// Whatever they think with has to have been taught just what they see and decide now
		if ( taught != brain.Sees )
			try { taught = brain.For( sees, decides, Rules ).Sees; }
			catch ( ArgumentException e ) { throw new Exception( $"{BrainName} has to be trained again. {e.Message}" ); }

		if ( thinker is null ) thinker = new Thinker( brain );
		else thinker.Net = brain;
		senses.CopyTo( thinker.Input );
		deciding = true;
	}

	/// <summary>Make up their mind, now that they've thought.</summary>
	internal void Decide()
	{
		if ( Practice.IsOn )
		{
			record.Decide( senses, chosen );
			return;
		}

		Scores.Choose( thinker.Output, Options, chosen, MathX.Lerp( 3f, 0f, Skill.Clamp( 0f, 1f ) ), Game.Random );
	}

	/// <summary>Do what they decided, unless something somebody else just did means they can't.</summary>
	internal void Do()
	{
		if ( deciding && Active && Playing ) Act( chosen );
		deciding = false;
	}

	protected override void OnDestroy() => record?.Leave();
}

/// <summary>
/// What a player can see, as a list of numbers. Any size of number will do, because training works out the scale. Say what each thing
/// is if you can. Whatever's added one after another under the same name counts as one thing.
/// </summary>
public sealed class Senses
{
	float[] values = new float[32];
	readonly List<Part> parts = new();

	public int Count { get; private set; }

	internal void Clear()
	{
		Count = 0;
		parts.Clear();
	}

	/// <summary>Make sure it's the same as the first time.</summary>
	internal void MustBe( ref Parts first, string who )
	{
		first ??= [.. parts];
		var n = 0;
		foreach ( var part in first ) if ( n >= parts.Count || parts[n++] != part ) n = int.MaxValue;
		if ( n != parts.Count ) throw new Exception( $"{who}'s Look has to add the same things every time, but {Parts.Difference( first, [.. parts] )}" );
	}

	void Name( string name, int count )
	{
		if ( parts.Count > 0 && parts[^1].Name == name ) parts[^1] = (name, parts[^1].Length + count);
		else parts.Add( (name, count) );
	}
	internal void CopyTo( float[] to ) => Array.Copy( values, to, Count );
	internal ReadOnlySpan<float> All => values.AsSpan( 0, Count );

	public void Add( float value ) => Add( "", value );
	public void Add( bool value ) => Add( "", value );
	public void Add( Vector2 value ) => Add( "", value );
	public void Add( Vector3 value ) => Add( "", value );
	public void Add( ReadOnlySpan<float> all ) => Add( "", all );

	public void Add( string name, float value )
	{
		Name( name, 1 );
		if ( Count == values.Length )
			Array.Resize( ref values, Count * 2 );
		values[Count++] = float.IsFinite( value ) ? value : 0f;
	}

	/// <summary>Blank out everything added since there were this many. For finding out how much a sense matters.</summary>
	public void Erase( int from ) => Array.Clear( values, from, Count - from );

	public void Add( string name, bool value ) => Add( name, value ? 1f : 0f );
	public void Add( string name, Vector2 value ) { Add( name, value.x ); Add( name, value.y ); }
	public void Add( string name, Vector3 value ) { Add( name, value.x ); Add( name, value.y ); Add( name, value.z ); }
	public void Add( string name, ReadOnlySpan<float> all )
	{
		Name( name, all.Length );
		if ( Count + all.Length > values.Length )
			Array.Resize( ref values, Math.Max( Count * 2, Count + all.Length ) );
		foreach ( var x in all ) values[Count++] = float.IsFinite( x ) ? x : 0f;
	}
}

/// <summary>Gives every learned player its turn to think.</summary>
public sealed class LearnedPlayers : GameObjectSystem<LearnedPlayers>
{
	readonly List<LearnedPlayer> players = new();

	public LearnedPlayers( Scene scene ) : base( scene )
	{
		Listen( Stage.StartFixedUpdate, 0, Think, "Learned players" );
		Listen( Stage.StartUpdate, 0, () => Practice.Frame( Scene ), "Practice" );
	}

	readonly List<LearnedPlayer> ready = new();
	Thinker[] alike = new Thinker[16];

	void Think()
	{
		// While a scene's only being edited, nobody in it should be doing anything
		if ( Scene.IsEditor ) return;
		players.Clear();
		ready.Clear();
		Scene.GetAll( players );

		// In a multiplayer game, whoever a player belongs to does their thinking
		players.RemoveAll( p => !p.IsValid() || !p.Active || p.IsProxy );

		// If something's wrong with one player, the rest carry on
		foreach ( var player in players )
			try { player.Join( players ); }
			catch ( Exception e ) { player.Fail( e ); }
		foreach ( var player in players )
			try { if ( player.IsDue( Time.Delta ) ) ready.Add( player ); }
			catch ( Exception e ) { player.Fail( e ); }
		if ( ready.Count == 0 ) return;

		// They all look, then they all think, and then they all do something about it
		foreach ( var player in ready )
			try { player.Sense(); }
			catch ( Exception e ) { player.Fail( e ); }
		ThinkTogether();
		foreach ( var player in ready )
			try { player.Do(); }
			catch ( Exception e ) { player.Fail( e ); }
	}

	/// <summary>Everybody who has the same network thinks at once, and then they all make up their minds.</summary>
	void ThinkTogether()
	{
		using var _ = new Practice.Timed( Practice.Part.Keeping );
		if ( alike.Length < ready.Count ) alike = new Thinker[ready.Count * 2];
		for ( var i = 0; i < ready.Count; i++ )
		{
			if ( ready[i].Thinking?.Net is not { } brain ) continue;
			var count = 0;
			for ( var n = 0; n < ready.Count; n++ )
			{
				if ( ready[n].Thinking is not { } t || t.Net != brain ) continue;

				// Somebody before them had it as well, so they've all thought already
				if ( n < i ) break;
				alike[count++] = t;
			}
			using ( new Practice.Timed( Practice.Part.Thinking ) ) Thinker.ThinkTogether( alike.AsSpan( 0, count ) );
		}
		foreach ( var player in ready )
			try { if ( player.Thinking is not null ) player.Decide(); }
			catch ( Exception e ) { player.Fail( e ); }
	}
}
