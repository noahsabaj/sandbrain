using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Plays copies of the real game as fast as they'll go, and passes what happens to the trainer. It only
/// ever runs in the windowless games that the trainer starts, never in one that somebody is playing.
/// </summary>
public static class Practice
{
	/// <summary>Someone who watches each copy of the game, and says when to start it again.</summary>
	internal interface ITester
	{
		void Before( Scene copy );
		void After( Scene copy );
		bool HasFinished( Scene copy );
	}
	internal static ITester Tester;
	internal static float FrameTime => settings.Frame;

	const string Folder = "sandbrain";
	const float SliceSeconds = 0.2f;

	/// <summary>Whether this game is only here for practice. Skip things like saving high scores if it is.</summary>
	public static bool IsOn => Running && !settings.Playtest;

	/// <summary>
	/// How far through practice it is, from 0 to 1. For help that beginners need, such as little rewards for doing something
	/// sensible, which should be gone by the time they can manage without it.
	/// </summary>
	public static float Progress { get; private set; }

	static bool Running => settings is not null || (Application.IsHeadless && Begin());

	static readonly string me = Guid.NewGuid().ToString( "N" )[..8];
	static readonly List<Scene> copies = new();
	static readonly Dictionary<string, Class> classes = new();
	static PracticeSettings settings;
	static bool looked, busy;
	static int ticks;
	static RealTimeSince sinceNets;

	static bool Begin()
	{
		if ( looked ) return false;
		looked = true;
		settings = FileSystem.Data.ReadJsonOrDefault<PracticeSettings>( $"{Folder}/practice.json" );
		if ( settings is not null )
			Log.Info( $"s&brain: practising in {settings.Copies} copies of {settings.Scene}" );
		return settings is not null;
	}

	// --- Where the time goes ---

	internal enum Part { Senses, Thinking, Keeping, Sending, Everything }

	/// <summary>Counts the time until it's disposed of.</summary>
	internal readonly ref struct Timed( Part part )
	{
		readonly long began = Stopwatch.GetTimestamp();
		public void Dispose() => spent[(int)part] += Stopwatch.GetTimestamp() - began;
	}
	static readonly long[] spent = new long[5];
	internal static int Decisions;
	static RealTimeSince sinceMeasured, sinceFrame;
	static double played, waited;

	static void SayWhereTimeGoes()
	{
		if ( !settings.Measure || sinceMeasured < 5f ) return;
		var each = 1e6 / Stopwatch.Frequency / Math.Max( 1, Decisions );
		Log.Info( $"MEASURE {Decisions / (float)sinceMeasured:0} decisions a second, {played / (float)sinceMeasured:0}x real time. Each takes: {string.Join( ", ", spent.Select( ( t, i ) => $"{(Part)i} {t * each:0.0} us" ) )}. Waiting for the trainer {waited / sinceMeasured:P0} of the time" );
		Array.Clear( spent );
		(Decisions, played, waited, sinceMeasured) = (0, 0, 0, 0f);
	}

	// --- Playing ---

	/// <summary>Everyone who shares a network.</summary>
	internal sealed class Class
	{
		public Kind Kind;
		public int Version, Sent;
		public NeuralNet Net;
		public readonly List<Fragment> Finished = new();
		public readonly Stack<Fragment> Spare = new();
		public readonly List<(string Name, float Value)> Said = new();
	}

	internal static Record Join( LearnedPlayer player, Parts sees, Parts decides )
	{
		if ( !classes.TryGetValue( player.BrainName, out var c ) )
		{
			var kind = new Kind { Name = player.BrainName, Rules = player.Rules, Sees = sees, Decides = decides, Hidden = player.Hidden, Habits = player.Habits, Memory = player.Memory, Notes = player.Notes, Plan = player.Thinks( sees.Total, decides.Total ), Patience = player.Patience };
			classes[player.BrainName] = c = new Class { Kind = kind };
			using var p = new Parcel();
			var version = SandbrainVersion.Current;
			p.Pass( ref version );
			kind.Pass( p );
			FileSystem.Data.WriteAllBytes( $"{Folder}/player_{kind.Name}_{me}.bin", p.Seal() );
			FindNets();
		}
		if ( Parts.Difference( c.Kind.Sees, sees ) is { } difference ) throw new Exception( $"Two {player.BrainName}s don't see the same things: {difference}. Give them different BrainNames, or have them see the same" );
		return new Record( c );
	}

	/// <summary>Called each frame of every scene. The one the game started with runs all the copies.</summary>
	internal static void Frame( Scene scene )
	{
		if ( busy || !Running || copies.Contains( scene ) )
			return;

		busy = true;
		try
		{
			while ( copies.Count < settings.Copies ) copies.Add( MakeCopy() );
			if ( copies.Any( x => x.IsLoading ) )
			{
				foreach ( var copy in copies ) Tick( copy );
				return;
			}
			if ( settings.Playtest && Tester is null )
				return;

			if ( sinceNets > 0.25f )
				FindNets();

			// Don't get ahead of the trainer, because old experience is no use to it
			var wait = classes.Values.Any( c => c.Sent > 4 && FileSystem.Data.FileExists( FileFor( c, c.Sent - 4 ) ) );
			if ( wait ) waited += Math.Min( sinceFrame, 0.5f );
			sinceFrame = 0;
			if ( wait ) return;

			RealTimeSince began = 0;
			while ( began < SliceSeconds )
				for ( var i = 0; i < copies.Count; i++ )
				{
					Tester?.Before( copies[i] );
					Tick( copies[i] );
					Tester?.After( copies[i] );
					if ( Tester?.HasFinished( copies[i] ) != true )
						continue;
					var old = copies[i];
					copies[i] = MakeCopy();
					old.Destroy();
					return;
				}
			using ( new Timed( Part.Sending ) )
				foreach ( var c in classes.Values ) Send( c );
			SayWhereTimeGoes();
		}
		finally { busy = false; }
	}

	static Scene MakeCopy()
	{
		var file = ResourceLibrary.GetAll<SceneFile>().FirstOrDefault( x => x.ResourcePath.EndsWith( settings.Scene, StringComparison.OrdinalIgnoreCase ) )
			?? throw new Exception( $"s&brain couldn't find the scene {settings.Scene}" );
		var copy = new Scene();
		using ( copy.Push() )
			copy.Load( file );
		return copy;
	}

	static void Tick( Scene copy )
	{
		using var _ = copy.Push();
		using ( new Timed( Part.Everything ) ) copy.GameTick( settings.Frame );
		played += settings.Frame;

		// Nobody's looking, and posing characters is half the work. New ones don't turn up often
		if ( !settings.Bodies && (copy.IsLoading || ticks++ % 32 < copies.Count) )
			foreach ( var body in copy.GetAllComponents<SkinnedModelRenderer>().ToArray() )
				body.Enabled = false;
	}

	// --- To the trainer and back ---

	static string FileFor( Class c, int number ) => $"{Folder}/moves_{c.Kind.Name}_{me}_{number}.bin";

	static void Send( Class c )
	{
		if ( c.Finished.Count == 0 )
			return;
		using var p = new Parcel();
		var (fragments, notes) = (c.Finished.Count, c.Said.Count);
		p.Pass( ref c.Kind.Name );
		p.Pass( ref fragments );
		foreach ( var f in c.Finished )
		{
			f.Pass( p, c.Kind );
			c.Spare.Push( f );
		}
		p.Pass( ref notes );
		foreach ( var (name, value) in c.Said )
		{
			var (n, v) = (name, value);
			p.Pass( ref n );
			p.Pass( ref v );
		}
		FileSystem.Data.WriteAllBytes( FileFor( c, c.Sent++ ), p.Seal() );
		c.Finished.Clear();
		c.Said.Clear();
	}

	/// <summary>Pick up the trainer's latest networks.</summary>
	static void FindNets()
	{
		sinceNets = 0;
		foreach ( var c in classes.Values )
		{
			var path = $"{Folder}/net_{c.Kind.Name}.bin";
			if ( !FileSystem.Data.FileExists( path ) || FileSystem.Data.ReadAllBytes( path ).ToArray() is not { } bytes || !Parcel.IsWhole( bytes, bytes.Length ) )
				continue;
			using var p = new Parcel( bytes, bytes.Length );
			var lesson = new Lesson();
			lesson.Pass( p );
			if ( lesson.Version == c.Version )
				continue;
			(c.Version, Progress) = (lesson.Version, lesson.Progress);
			c.Net = lesson.Net;
		}
	}
}

/// <summary>Everything one player does in practice.</summary>
internal sealed class Record( Practice.Class c )
{
	Thinker mind;
	Fragment now;
	float reward;
	bool open, forgot;

	public void Reward( float amount ) => reward += amount;
	public void Note( string name, float value ) => c.Said.Add( (name, value) );

	/// <summary>Lose everything they were remembering. The trainer has to know, or it would learn from what they no longer had on their mind.</summary>
	public void Forget()
	{
		mind = null;
		if ( open ) forgot = true;
		else if ( now is { Steps: > 0 } ) now.Forgot[now.Steps - 1] = 1;
		else if ( now is not null ) Array.Clear( now.Remembered );
	}

	public void RoundOver()
	{
		if ( open ) Close( true );
		Forget();
		reward = 0f;
	}

	/// <summary>The last decision is over, and this is how it went.</summary>
	void Close( bool ended )
	{
		(now.Rewards[now.Steps], now.Ended[now.Steps], now.Forgot[now.Steps]) = (reward, (byte)(ended ? 1 : 0), (byte)(forgot ? 1 : 0));
		now.Steps++;
		(reward, open, forgot) = (0f, false, false);
	}

	/// <summary>Finish with the last decision and get ready for another. Returns who's to think about it, or null if there's nothing to think with yet and it's been chosen by chance.</summary>
	public Thinker Begin( Senses senses, byte[] chosen )
	{
		// Nothing to go on until the trainer sends the first network
		if ( c.Net is null )
		{
			var likely = (c.Kind.Habits ?? Enumerable.Repeat( 1f, c.Kind.Decides.Total )).Select( x => MathF.Log( MathF.Max( x, 1e-4f ) ) ).ToArray();
			Scores.Choose( likely, c.Kind.Decides.Lengths, chosen, 1f, Game.Random );
			reward = 0f;
			return null;
		}

		if ( open )
			Close( false );
		if ( now is not null && (now.Steps >= Fragment.Longest || (now.Version != c.Version && now.Steps >= Fragment.Longest / 2)) )
		{
			senses.All.CopyTo( now.After );
			c.Finished.Add( now );
			now = null;
		}
		if ( mind is null ) mind = new Thinker( c.Net );
		else mind.Net = c.Net;
		if ( now is null )
		{
			now = c.Spare.TryPop( out var spare ) ? spare : new Fragment( c.Kind );
			now.Clear();
			now.Version = c.Version;
			mind.Remembered.CopyTo( now.Remembered, 0 );
		}
		return mind;
	}

	/// <summary>Choose, now that they've thought, and keep a record of it.</summary>
	public void Decide( Senses senses, byte[] chosen )
	{
		now.See( senses.All );
		now.LogChances[now.Steps] = Scores.Choose( mind.Output, c.Kind.Decides.Lengths, chosen, 1f, Game.Random );
		chosen.CopyTo( now.Choices, now.Steps * chosen.Length );

		// Whatever happened between rounds wasn't their doing
		(reward, open) = (0f, true);
	}

	/// <summary>The player is gone. What they did still counts, if they saw their round through.</summary>
	public void Leave()
	{
		if ( now is null || open || now.Steps == 0 || now.Ended[now.Steps - 1] == 0 )
			return;
		c.Finished.Add( now );
		now = null;
	}
}
