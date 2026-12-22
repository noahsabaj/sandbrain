using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Plays copies of the real game as fast as they'll go, and passes what happens to the trainer. It only
/// ever runs in the windowless games that the trainer starts, never in one that somebody is playing.
/// </summary>
public static class Practice
{
	/// <summary>What the trainer asked for.</summary>
	public sealed class Settings
	{
		public string Scene { get; set; }

		/// <summary>Copies of the scene in each game. They share static variables, so use 1 if the game relies on those.</summary>
		public int Copies { get; set; } = 8;

		/// <summary>Seconds of game time in each frame.</summary>
		public float Frame { get; set; } = 0.02f;

		/// <summary>Leave character models on, for games that depend on them, such as for hitboxes on bones.</summary>
		public bool Bodies { get; set; }
	}

	const string Folder = "sandbrain", SettingsFile = "sandbrain/practice.json";
	const float SliceSeconds = 0.2f;

	/// <summary>Whether this game is only here for practice. Skip things like saving high scores if it is.</summary>
	public static bool IsOn => settings is not null || (Application.IsHeadless && Begin());

	static readonly string me = Guid.NewGuid().ToString( "N" )[..8];
	static readonly List<Scene> copies = new();
	static readonly Dictionary<string, Class> classes = new();
	static Settings settings;
	static bool looked, busy;
	static RealTimeSince sinceNets;

	static bool Begin()
	{
		if ( looked )
			return settings is not null;
		looked = true;
		settings = FileSystem.Data.ReadJsonOrDefault<Settings>( SettingsFile );
		if ( settings is not null )
			Log.Info( $"s&brain: practising in {settings.Copies} copies of {settings.Scene}" );
		return settings is not null;
	}

	/// <summary>Everyone who shares a network.</summary>
	internal sealed class Class
	{
		public string Name;
		public int Inputs, Version, Sent;
		public int[] Choices;
		public NeuralNet Net;
		public readonly List<Fragment> Finished = new();
		public readonly List<(string Name, float Value)> Notes = new();
	}

	/// <summary>One player's decisions in order, and what they saw next.</summary>
	internal sealed class Fragment
	{
		public int Version, Steps;
		public readonly List<float> Seen = new(), Chances = new(), Rewards = new();
		public readonly List<byte> Chosen = new();
		public readonly List<bool> Ended = new();
		public float[] After;
	}

	internal static Record Join( LearnedPlayer player, int inputs )
	{
		if ( !classes.TryGetValue( player.BrainName, out var c ) )
		{
			classes[player.BrainName] = c = new Class { Name = player.BrainName, Inputs = inputs, Choices = player.Choices };
			FileSystem.Data.WriteJson( $"{Folder}/player_{c.Name}.json", new { c.Name, c.Inputs, c.Choices, player.Hidden, player.Patience } );
			FindNets();
		}
		return new Record( c );
	}

	/// <summary>Called each frame of every scene. The one the game started with runs all the copies.</summary>
	internal static void Frame( Scene scene )
	{
		if ( busy || !IsOn || copies.Contains( scene ) )
			return;

		busy = true;
		try
		{
			if ( copies.Count == 0 )
				MakeCopies();

			if ( copies.Any( x => x.IsLoading ) )
			{
				foreach ( var copy in copies ) Tick( copy );
				return;
			}

			if ( sinceNets > 0.25f )
				FindNets();

			// Don't get ahead of the trainer, because old experience is no use to it
			if ( classes.Values.Any( c => c.Sent > 4 && FileSystem.Data.FileExists( FileFor( c, c.Sent - 4 ) ) ) )
				return;

			RealTimeSince began = 0;
			while ( began < SliceSeconds )
				foreach ( var copy in copies ) Tick( copy );
			foreach ( var c in classes.Values )
				Send( c );
		}
		finally { busy = false; }
	}

	static void MakeCopies()
	{
		var file = ResourceLibrary.GetAll<SceneFile>().FirstOrDefault( x => x.ResourcePath.EndsWith( settings.Scene, StringComparison.OrdinalIgnoreCase ) )
			?? throw new Exception( $"s&brain couldn't find the scene {settings.Scene}" );
		for ( var i = 0; i < settings.Copies; i++ )
		{
			var copy = new Scene();
			copies.Add( copy );
			using ( copy.Push() )
				copy.Load( file );
		}
	}

	static void Tick( Scene copy )
	{
		using var _ = copy.Push();
		copy.GameTick( settings.Frame );

		// Nobody's looking, and posing characters is half the work
		if ( !settings.Bodies )
			foreach ( var body in copy.GetAllComponents<SkinnedModelRenderer>().ToArray() )
				body.Enabled = false;
	}

	static string FileFor( Class c, int number ) => $"{Folder}/moves_{c.Name}_{me}_{number}.bin";

	static void Send( Class c )
	{
		if ( c.Finished.Count == 0 )
			return;

		using var memory = new MemoryStream();
		using var w = new BinaryWriter( memory );
		w.Write( 0 );
		w.Write( c.Name );
		w.Write( c.Inputs );
		w.Write( c.Choices.Length );
		w.Write( c.Finished.Count );
		foreach ( var f in c.Finished )
		{
			w.Write( f.Version );
			w.Write( f.Steps );
			foreach ( var x in f.Seen ) w.Write( x );
			foreach ( var x in f.Chosen ) w.Write( x );
			foreach ( var x in f.Chances ) w.Write( x );
			foreach ( var x in f.Rewards ) w.Write( x );
			foreach ( var x in f.Ended ) w.Write( x );
			for ( var i = 0; i < c.Inputs; i++ ) w.Write( f.After is null ? 0f : f.After[i] );
		}
		w.Write( c.Notes.Count );
		foreach ( var (name, value) in c.Notes ) { w.Write( name ); w.Write( value ); }
		w.Flush();

		// The length comes first, so the trainer can tell when it has all of the file
		var bytes = memory.ToArray();
		BitConverter.TryWriteBytes( bytes.AsSpan( 0, 4 ), bytes.Length );
		FileSystem.Data.WriteAllBytes( FileFor( c, c.Sent++ ), bytes );
		c.Finished.Clear();
		c.Notes.Clear();
	}

	/// <summary>Pick up the trainer's latest networks.</summary>
	static void FindNets()
	{
		sinceNets = 0;
		foreach ( var c in classes.Values )
		{
			var path = $"{Folder}/net_{c.Name}.bin";
			if ( !FileSystem.Data.FileExists( path ) )
				continue;
			using var r = new BinaryReader( new MemoryStream( FileSystem.Data.ReadAllBytes( path ).ToArray() ) );
			if ( r.BaseStream.Length < 8 || r.ReadInt32() != r.BaseStream.Length )
				continue;
			var version = r.ReadInt32();
			if ( version == c.Version )
				continue;
			var sizes = new int[r.ReadInt32()];
			for ( var i = 0; i < sizes.Length; i++ ) sizes[i] = r.ReadInt32();
			var weights = new float[r.ReadInt32()];
			for ( var i = 0; i < weights.Length; i++ ) weights[i] = r.ReadSingle();
			if ( c.Net is null ) c.Net = new NeuralNet( sizes, weights );
			else c.Net.SetParameters( weights );
			c.Version = version;
		}
	}
}

/// <summary>Everything one player does in practice.</summary>
internal sealed class Record
{
	const int Longest = 64;

	readonly Practice.Class c;
	readonly float[] chances;
	Practice.Fragment now;
	float reward;
	bool open;

	public Record( Practice.Class c )
	{
		this.c = c;
		chances = new float[c.Choices.Max()];
	}

	public void Reward( float amount ) => reward += amount;
	public void Note( string name, float value ) => c.Notes.Add( (name, value) );

	public void RoundOver()
	{
		if ( open ) Close( true );
		reward = 0f;
	}

	/// <summary>The last decision is over, and this is how it went.</summary>
	void Close( bool ended )
	{
		now.Rewards.Add( reward );
		now.Ended.Add( ended );
		now.Steps++;
		reward = 0f;
		open = false;
	}

	public void Decide( Senses senses, byte[] chosen )
	{
		if ( senses.Count != c.Inputs )
			throw new Exception( $"{c.Name} saw {senses.Count} numbers this time and {c.Inputs} at first. It has to be the same every time." );

		// Nothing to go on until the trainer sends the first network
		if ( c.Net is null )
		{
			for ( var g = 0; g < chosen.Length; g++ )
				chosen[g] = (byte)Game.Random.Int( 0, c.Choices[g] - 1 );
			reward = 0f;
			return;
		}

		if ( open )
			Close( false );
		if ( now is not null && (now.Steps >= Longest || (now.Version != c.Version && now.Steps >= Longest / 2)) )
		{
			now.After = senses.All.ToArray();
			c.Finished.Add( now );
			now = null;
		}
		now ??= new Practice.Fragment { Version = c.Version };

		senses.CopyTo( c.Net.Input );
		var scores = c.Net.Think();
		var logChance = 0f;
		for ( int g = 0, start = 0; g < chosen.Length; start += c.Choices[g++] )
		{
			var part = chances.AsSpan( 0, c.Choices[g] );
			Scores.ToChances( scores.AsSpan( start, c.Choices[g] ), part );
			var random = Game.Random.Float();
			var pick = 0;
			while ( pick < part.Length - 1 && (random -= part[pick]) > 0f ) pick++;
			chosen[g] = (byte)pick;
			logChance += MathF.Log( part[pick] + 1e-10f );
			now.Chosen.Add( (byte)pick );
		}
		foreach ( var x in senses.All ) now.Seen.Add( x );
		now.Chances.Add( logChance );
		open = true;
	}

	/// <summary>The player is gone. What they did still counts, if they saw their round through.</summary>
	public void Leave()
	{
		if ( now is null || open || now.Steps == 0 || !now.Ended[^1] )
			return;
		c.Finished.Add( now );
		now = null;
	}
}
