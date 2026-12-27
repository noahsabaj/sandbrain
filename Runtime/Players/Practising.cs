using System;
using System.Linq;

namespace Sandbrain;

/// <summary>The names by which a game and the program that runs it find each other's files. Both of them have these.</summary>
internal static class Protocol
{
	/// <summary>The folder they leave things in, in the game's data.</summary>
	public const string Folder = "sandbrain";

	/// <summary>What to do: <see cref="PracticeSettings"/>.</summary>
	public const string Settings = "practice.json";

	/// <summary>Who's to learn, what they did, and the latest network for them, at the start of each file's name.</summary>
	public const string Player = "player_", Moves = "moves_", Net = "net_";

	/// <summary>What a game says in its log once it's going.</summary>
	public const string Practising = "s&brain: practising in";

	/// <summary>Where a game's networks are, among its code.</summary>
	public const string Brains = "Sandbrain/Brains";
}

/// <summary>What the games are asked to do.</summary>
public sealed class PracticeSettings
{
	public string Scene { get; set; }

	/// <summary>Copies of the scene in each game. They share static variables, so use 1 if the game relies on those.</summary>
	public int Copies { get; set; } = 8;

	/// <summary>Seconds of game time in each frame.</summary>
	public float Frame { get; set; } = 0.02f;

	/// <summary>Leave character models on, for games that depend on them, such as for hitboxes on bones.</summary>
	public bool Bodies { get; set; }

	/// <summary>Say where the time goes, every few seconds.</summary>
	public bool Measure { get; set; }

	/// <summary>A tester is playing the game as people would, so nobody in it is practising.</summary>
	public bool Playtest { get; set; }
}

/// <summary>One kind of player: what they see and decide, and how they're to learn. It's what a game tells the trainer first.</summary>
public sealed class Kind
{
	public string Name = "";

	/// <summary>What they see, and what they decide.</summary>
	public Parts Sees = [], Decides = [];

	/// <summary>The sizes of the network's hidden layers.</summary>
	public int[] Hidden = UsualHidden;

	/// <summary>What <see cref="Hidden"/> and <see cref="Patience"/> are for a player who doesn't say.</summary>
	internal static int[] UsualHidden => [64, 64];
	internal const float UsualPatience = 0.99f;

	/// <summary>The score that an option starts with, to be chosen about as often as its habit says.</summary>
	internal static float Lean( float habit ) => MathF.Log( MathF.Max( habit, 1e-4f ) );

	/// <summary>How many numbers they can remember from one decision to the next, and how many pages of notes they keep, for facts that change.</summary>
	public int Memory, Notes;
	public int Remembers => Plan.Remembers;

	/// <summary>How they think. If you don't say, it's layers of those sizes, with that memory and those notes.</summary>
	public Plan Plan
	{
		get => plan ??= Plan.Usual( [Sees.Total, .. Hidden, Decides.Total], Memory, Notes );
		set => plan = value;
	}
	Plan plan;

	/// <summary>How likely each option is before anything's been learned, group after group. Equal if it's null.</summary>
	public float[] Habits;

	/// <summary>The version of the game's rules, so nobody uses a network that was taught to play by others.</summary>
	public string Rules = "";

	/// <summary>How far ahead they care, per decision, for practice in the real game.</summary>
	public float Patience;

	/// <summary>What's different about them now, in words, or null if they're the same.</summary>
	public static string Difference( Kind was, Kind now )
	{
		string Say( string what, string difference ) => difference is null ? null : $"What they {what} has changed: {difference}";
		return Say( "see", Parts.Difference( was.Sees, now.Sees ) ) ?? Say( "decide", Parts.Difference( was.Decides, now.Decides ) )
			?? (was.Plan.Same( now.Plan ) ? null : $"They used to have {was.Plan.Words}, and now it's {now.Plan.Words}");
	}

	public void Pass( Parcel p )
	{
		var (sees, decides, thinks, words) = p.IsReading ? ("", "", "", "") : ($"{Sees}", $"{Decides}", $"{Plan}", Plan.Words);
		p.Pass( ref Name );
		p.Pass( ref Rules );
		p.Pass( ref sees );
		p.Pass( ref decides );
		p.Pass( ref thinks );
		p.Pass( ref words );
		p.Pass( ref Hidden );
		if ( p.IsReading ) (Sees, Decides, Plan) = (Parts.From( sees ), Parts.From( decides ), Plan.From( thinks, words ));
		p.Pass( ref Habits );
		p.Pass( ref Patience );
	}
}

/// <summary>What the trainer gives the games each time it's learned something: how far through practice it is, and the latest network.</summary>
public sealed class Lesson
{
	public int Version;
	public float Progress;
	public NeuralNet Net;

	public void Pass( Parcel p )
	{
		p.Pass( ref Version );
		p.Pass( ref Progress );
		var file = Net?.Save( new Label(), exact: true );
		p.Pass( ref file );
		if ( p.IsReading ) Net = NeuralNet.Load( file );
	}
}

/// <summary>One player's decisions in order.</summary>
public sealed class Fragment
{
	/// <summary>The most decisions there can be in one.</summary>
	public const int Longest = 64;

	/// <summary>Which of the trainer's networks made them, and how many there are.</summary>
	public int Version, Steps;

	/// <summary>Everything they saw.</summary>
	public float[] Seen;

	/// <summary>
	/// What they chose, the log of how likely they were to, what they got for it, and whether that was the end of a round: 1 if it was, or 2
	/// if they only stopped playing for a while, and remember everything when they come back.
	/// </summary>
	public byte[] Choices, Ended;
	public float[] LogChances, Rewards;

	/// <summary>Whether they lost everything they were remembering between this decision and the next, in the middle of a round.</summary>
	public byte[] Forgot;

	/// <summary>What they saw after the last decision, to judge how things stood when it was cut off.</summary>
	public float[] After;

	/// <summary>What they remembered before the first decision.</summary>
	public float[] Remembered;

	public Fragment( Kind kind, int longest = Longest )
	{
		Seen = new float[longest * kind.Sees.Total];
		(Choices, Ended, Forgot) = (new byte[longest * kind.Decides.Lengths.Length], new byte[longest], new byte[longest]);
		(LogChances, Rewards) = (new float[longest], new float[longest]);
		(After, Remembered) = (new float[kind.Sees.Total], new float[kind.Remembers]);
	}

	/// <summary>Whether they came to this decision with nothing on their mind, because of what happened after the one before.</summary>
	public bool Blank( int step ) => step > 0 && step <= Steps && (Ended[step - 1] == 1 || Forgot[step - 1] != 0);

	/// <summary>Empty it, to be used again.</summary>
	public void Clear() => Steps = 0;

	/// <summary>How what they last decided turned out.</summary>
	/// <param name="started">Whether that's all there is to say about it so far. If not, they've been sitting out, and this comes on top.</param>
	public void CameTo( float reward, bool ended, bool started )
	{
		if ( Steps == 0 )
		{
			// They decided it before this began. All that matters now is that it's over
			if ( ended ) Array.Clear( Remembered );
			return;
		}
		Rewards[Steps - 1] = started ? reward : Rewards[Steps - 1] + reward;
		if ( ended || started ) Ended[Steps - 1] = (byte)(ended ? 1 : 0);
	}

	/// <summary>They'd nothing to decide when this was cut off, so there's nothing to judge how things stood by.</summary>
	public void Pause()
	{
		if ( Steps > 0 && Ended[Steps - 1] == 0 ) Ended[Steps - 1] = 2;
	}

	/// <summary>Keep what somebody sees as they make their next decision.</summary>
	public void See( ReadOnlySpan<float> seen ) => seen.CopyTo( Seen.AsSpan( Steps * seen.Length ) );

	/// <summary>Put it in a parcel, or take it out of one.</summary>
	public void Pass( Parcel p, Kind kind )
	{
		p.Pass( ref Version );
		p.Pass( ref Steps );
		p.PassBriefly( Seen, Steps * kind.Sees.Total );
		p.Pass( Choices, Steps * kind.Decides.Lengths.Length );
		p.Pass( Ended, Steps );
		p.Pass( Forgot, Steps );
		foreach ( var (all, length) in new[] { (LogChances, Steps), (Rewards, Steps), (After, kind.Sees.Total), (Remembered, kind.Remembers) } ) p.Pass( all, length * 4 );
	}
}
