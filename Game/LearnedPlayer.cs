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
	/// <summary>How many options there are, for each thing decided at once. [5, 2] could be a direction, and whether to jump.</summary>
	public abstract int[] Choices { get; }

	/// <summary>Add everything they can see, always in the same order and the same amount.</summary>
	protected abstract void Look( Senses see );

	/// <summary>Do what was decided. One option from each of <see cref="Choices"/>.</summary>
	protected abstract void Act( ReadOnlySpan<byte> chosen );

	/// <summary>Whether there's anything to decide right now. Not while they're dead or waiting, for example.</summary>
	protected virtual bool Playing => true;

	/// <summary>Seconds between decisions.</summary>
	public virtual float ThinkEvery => 0.1f;

	/// <summary>The sizes of the network's hidden layers.</summary>
	public virtual int[] Hidden => [64, 64];

	/// <summary>
	/// How many numbers they can remember from one decision to the next, for as long as a round lasts. 0 means they
	/// only ever react to what's in front of them. Somebody who can only see what's in front of their eyes needs some.
	/// </summary>
	public virtual int Memory => 0;

	/// <summary>
	/// How many pages of notes they keep, for facts that change: which rooms are empty, who has the key. It's better than
	/// <see cref="Memory"/> at replacing one thing it knows without losing the others. They can have both. 4 is plenty.
	/// </summary>
	public virtual int Notes => 0;

	/// <summary>
	/// Have them predict what they'll sense next, all the time. It teaches their memory what's worth keeping, and lets
	/// them be surprised. They need a <see cref="Memory"/> for it.
	/// </summary>
	public virtual bool LooksAhead => false;

	/// <summary>
	/// How much they like being surprised, for players who should go and find things out. In practice, each decision that
	/// leads to something unexpected is worth this much. They have to look ahead.
	/// </summary>
	public virtual float Curiosity => 0f;

	/// <summary>
	/// Add the truth about things they can't see but should be trying to work out, such as where somebody is hiding. It's
	/// only used in practice, to judge their guesses. They never see it themselves.
	/// </summary>
	protected virtual void Wonder( Senses truth ) { }

	/// <summary>Their guesses at what they can't see, in the order that <see cref="Wonder"/> has them. Null if they've never learned to.</summary>
	public float[] Guess()
	{
		if ( thoughts is null || Brains.FindAhead( BrainName ) is not { Guesses: > 0 } ahead ) return null;
		return ahead.Next( thoughts, Choices, chosen )[^ahead.Guesses..].ToArray();
	}

	/// <summary>What they think is about to happen: for each step ahead, everything they'd sense, then their guesses.</summary>
	public List<float[]> Imagine( int steps )
	{
		if ( thoughts is null || Brains.FindAhead( BrainName ) is not { } ahead ) return new();
		return ahead.Imagine( Own ?? Brains.Find( BrainName ), thoughts, remembers, Choices, chosen, steps, Random.Shared );
	}

	/// <summary>
	/// How unexpected the latest moment was. 0 is just as they thought, and 1 is as if they knew nothing. It takes as long to work
	/// out as another thought, so it's 0 until the decision after the first time you ask.
	/// </summary>
	public float Surprise
	{
		get
		{
			watched = true;
			return surprise;
		}
	}
	float surprise;
	bool watched;
	float[] thoughts;

	/// <summary>How far ahead they care, per decision. 0.99 is about 100 decisions.</summary>
	public virtual float Patience => 0.99f;

	/// <summary>How likely each option is before they've learned anything, group after group. Equal if it's null.</summary>
	public virtual float[] Habits => null;

	/// <summary>Players with the same name share a network. The component's own name, unless you change it.</summary>
	public virtual string BrainName => GetType().Name;

	/// <summary>1 plays as well as it can. Lower makes worse choices more often. Always 1 in practice.</summary>
	[Property, Range( 0f, 1f )] public float Skill { get; set; } = 1f;

	/// <summary>
	/// Go on learning from their own life, with a network of their own, so that players who started the same
	/// grow apart. They need to be told what's good while the game's being played, just as in practice.
	/// </summary>
	[Property] public bool KeepsLearning { get; set; }

	/// <summary>Their own network, if they keep learning. Save it to have the same person back another day.</summary>
	public NeuralNet Own { get; set; }

	/// <summary>Whether it has a trained network, or is practising to get one.</summary>
	public bool HasBrain => Practice.Teaches( this ) || Brains.Find( BrainName ) is not null;

	/// <summary>Whether it plays the game for a playtest, rather than being part of it.</summary>
	internal virtual bool IsTester => false;

	readonly Senses senses = new(), truths = new();
	Record record;
	byte[] chosen;
	float[] remembers;
	LifeLearner life;

	/// <summary>Something good happened, or something bad if it's below zero. Only matters to those who are learning.</summary>
	protected void Reward( float amount )
	{
		record?.Reward( amount );
		life?.Reward( amount );
	}

	/// <summary>Their round has ended, so nothing after this is their doing. They forget everything they were remembering.</summary>
	protected void RoundOver()
	{
		record?.RoundOver();
		life?.RoundOver();
		if ( remembers is not null ) Array.Clear( remembers );
		thoughts = null;
		deciding = false;
	}

	/// <summary>Lose everything they were remembering.</summary>
	protected void Forget()
	{
		record?.Forget();
		if ( remembers is not null ) Array.Clear( remembers );
	}

	/// <summary>Keep track of a number, such as how long they lasted. The trainer shows you the average.</summary>
	protected void Note( string name, float value ) => record?.Note( name, value );

	/// <summary>
	/// How far they are through the time between two thoughts, or -1 before the first. Players who share a network think at the same
	/// moment, up to four of them, because that takes half as long. The others think at other moments, so that it isn't all in one frame.
	/// </summary>
	float clock = -1f;
	bool owed, skip;

	internal void Join( List<LearnedPlayer> players )
	{
		if ( clock >= 0f ) return;
		var alike = players.Where( p => p.clock >= 0f && p.BrainName == BrainName && p.ThinkEvery == ThinkEvery ).ToArray();
		clock = alike.Length % NeuralNet.Seats > 0 ? alike[^1].clock : Game.Random.Float( 0f, ThinkEvery );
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
		(Thinking, deciding) = (null, false);
		if ( RealTime.Now - complained < 5f ) return;
		complained = RealTime.Now;
		Log.Error( e );
	}

	/// <summary>The network they're about to think with, or null if they haven't one.</summary>
	internal NeuralNet Thinking { get; private set; }
	internal float[] Remembering { get; private set; }
	bool deciding;

	/// <summary>Take in what's around them, ready to think about it.</summary>
	internal void Sense()
	{
		senses.Clear();
		using ( new Practice.Timed( Practice.Part.Senses ) ) Look( senses );
		Practice.Decisions++;
		chosen ??= new byte[Choices.Length];
		deciding = true;
		Thinking = null;

		if ( Practice.Teaches( this ) )
		{
			truths.Clear();
			Wonder( truths );
			record ??= Practice.Join( this, senses.Count, truths.Count );
			(Thinking, Remembering) = record.Begin( senses, chosen );
			return;
		}

		var brain = Own ?? Brains.Find( BrainName );
		if ( brain is null )
		{
			deciding = false;
			return;
		}
		if ( !KeepsLearning ) life = null;
		else if ( life is null || life.Net != Own )
		{
			brain = Own ??= brain.Copy();
			life = new LifeLearner( Own, Choices ) { Patience = Patience };
		}
		if ( brain.Sizes[0] != senses.Count )
			throw new Exception( $"{BrainName} was trained to see {brain.Sizes[0]} numbers, but Look added {senses.Count}. Train it again." );
		if ( brain.Sizes[^1] != Choices.Sum() )
			throw new Exception( $"{BrainName} was trained to choose from {brain.Sizes[^1]} options, but Choices has {Choices.Sum()}. Train it again." );
		// They may have been given a different network since they last thought, and what they remember has to fit it
		if ( brain.Remembers > 0 && remembers?.Length != brain.Remembers ) remembers = new float[brain.Remembers];
		(Thinking, Remembering) = (brain, remembers);
	}

	/// <summary>Sit down to think, alongside others who use the same network.</summary>
	internal void Sit( int seat ) => senses.CopyTo( Thinking.InputOf( seat ) );

	/// <summary>Make up their mind, now that they've thought.</summary>
	internal void Decide( int seat )
	{
		var brain = Thinking;
		Thinking = null;
		if ( Practice.Teaches( this ) )
		{
			record.Decide( senses, truths, chosen, brain.OutputOf( seat ), brain.OnTheMindOf( seat ) );
			return;
		}

		var ahead = LooksAhead ? Brains.FindAhead( BrainName ) : null;
		if ( watched && ahead is not null && thoughts?.Length == brain.OnItsMind.Length ) surprise = ahead.Surprise( ahead.Next( thoughts, Choices, chosen ), senses.All );
		// Somebody who's learning has to try things, so they never settle entirely
		var loose = MathX.Lerp( 3f, 0f, Skill.Clamp( 0f, 1f ) );
		if ( life is not null ) loose = MathF.Max( loose, 1f );
		Scores.Choose( brain.OutputOf( seat ), Choices, chosen, loose, Game.Random );
		life?.Did( chosen );
		if ( ahead is not null )
		{
			if ( thoughts?.Length != brain.OnItsMind.Length ) thoughts = new float[brain.OnItsMind.Length];
			brain.OnTheMindOf( seat ).CopyTo( thoughts );
		}
	}

	/// <summary>Do what they decided, unless something somebody else just did means they can't.</summary>
	internal void Do()
	{
		if ( deciding && Active && Playing ) Act( chosen );
		deciding = false;
	}

	protected override void OnDestroy() => record?.Leave();
}

/// <summary>What a player can see, as a list of numbers. Any size of number will do, because training works out the scale.</summary>
public sealed class Senses
{
	float[] values = new float[32];

	public int Count { get; private set; }

	internal void Clear() => Count = 0;
	internal void CopyTo( float[] to ) => Array.Copy( values, to, Count );
	internal ReadOnlySpan<float> All => values.AsSpan( 0, Count );

	public void Add( float value )
	{
		if ( Count == values.Length )
			Array.Resize( ref values, Count * 2 );
		values[Count++] = float.IsFinite( value ) ? value : 0f;
	}

	/// <summary>Blank out everything added since there were this many. For finding out how much a sense matters.</summary>
	public void Erase( int from ) => Array.Clear( values, from, Count - from );

	public void Add( bool value ) => Add( value ? 1f : 0f );
	public void Add( Vector2 value ) { Add( value.x ); Add( value.y ); }
	public void Add( Vector3 value ) { Add( value.x ); Add( value.y ); Add( value.z ); }
	public void Add( ReadOnlySpan<float> all )
	{
		if ( Count + all.Length > values.Length )
			Array.Resize( ref values, Math.Max( Count * 2, Count + all.Length ) );
		all.CopyTo( values.AsSpan( Count ) );

		// Anything times zero is zero, unless it's infinite or isn't a number
		float a = 0f, b = 0f, c = 0f, d = 0f;
		var i = 0;
		for ( ; i + 4 <= all.Length; i += 4 )
		{
			var some = all.Slice( i, 4 );
			a += some[0] * 0f;
			b += some[1] * 0f;
			c += some[2] * 0f;
			d += some[3] * 0f;
		}
		for ( ; i < all.Length; i++ ) a += all[i] * 0f;
		if ( a + b + c + d != 0f )
			for ( var n = Count; n < Count + all.Length; n++ ) if ( !float.IsFinite( values[n] ) ) values[n] = 0f;
		Count += all.Length;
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
	readonly LearnedPlayer[] seated = new LearnedPlayer[NeuralNet.Seats];
	readonly float[][] memories = new float[NeuralNet.Seats][];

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

	void ThinkTogether()
	{
		using var _ = new Practice.Timed( Practice.Part.Keeping );
		for ( var i = 0; i < ready.Count; i++ )
		{
			if ( ready[i].Thinking is not { } brain ) continue;
			var count = 0;
			for ( var n = i; n < ready.Count && count < seated.Length; n++ )
			{
				if ( ready[n].Thinking != brain ) continue;
				ready[n].Sit( count );
				memories[count] = ready[n].Remembering;
				seated[count++] = ready[n];
			}
			using ( new Practice.Timed( Practice.Part.Thinking ) ) brain.ThinkTogether( count, memories );
			for ( var seat = 0; seat < count; seat++ )
				try { seated[seat].Decide( seat ); }
				catch ( Exception e ) { seated[seat].Fail( e ); }
		}
	}
}
