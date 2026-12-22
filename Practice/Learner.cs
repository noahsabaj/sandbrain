using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace Sandbrain;

/// <summary>One kind of player, learning from every game at once.</summary>
sealed class Learner
{
	public readonly string Name;
	public readonly int Inputs;
	public readonly int[] Choices;
	public readonly PpoSettings Settings;
	public int Waiting { get; private set; }

	readonly Ppo ppo;
	readonly List<Fragment> waiting = new();
	readonly Dictionary<string, (double Sum, int Count)> notes = new();
	int version, rounds, late;
	long total, reported;
	double reward, unsure, lastReport;

	public Learner( string name, int inputs, int[] choices, int[] hidden, float patience, float[] habits, int memory, bool foresee, int wonders, ulong seed )
	{
		(Name, Inputs, Choices) = (name, inputs, choices);
		ppo = new Ppo( inputs, choices, hidden, seed, habits, memory, foresee, wonders );
		Settings = new PpoSettings { Workers = 4, Patience = patience, Rate = 0.001f, BatchSize = memory > 0 ? 2048 : 1024, Epochs = 4, Exploration = 0.01f };
	}

	public void Read( BinaryReader r )
	{
		var (inputs, groups, memory, wonders, count) = (r.ReadInt32(), r.ReadInt32(), r.ReadInt32(), r.ReadInt32(), r.ReadInt32());
		float[] Floats( int n ) { var x = new float[n]; for ( var i = 0; i < n; i++ ) x[i] = r.ReadSingle(); return x; }
		for ( var n = 0; n < count; n++ )
		{
			var f = new Fragment { Version = r.ReadInt32(), Steps = r.ReadInt32() };
			f.Seen = Floats( f.Steps * inputs );
			f.Choices = r.ReadBytes( f.Steps * groups );
			f.LogChances = Floats( f.Steps );
			f.Rewards = Floats( f.Steps );
			f.Ended = Enumerable.Range( 0, f.Steps ).Select( _ => r.ReadBoolean() ).ToArray();
			f.After = Floats( inputs );
			f.Remembered = Floats( memory );
			f.Wondered = Floats( f.Steps * wonders );
			reward += f.Rewards.Sum();
			rounds += f.Ended.Count( e => e );

			// Something they'd hardly do any more isn't worth learning from
			if ( version - f.Version > 12 ) { late += f.Steps; continue; }
			waiting.Add( f );
			Waiting += f.Steps;
			total += f.Steps;
		}
		for ( var n = r.ReadInt32(); n > 0; n-- )
		{
			var (name, value) = (r.ReadString(), r.ReadSingle());
			var (sum, seen) = notes.GetValueOrDefault( name );
			notes[name] = (sum + value, seen + 1);
		}
	}

	public void Learn( float progress )
	{
		unsure = ppo.Study( waiting, Settings, progress );
		waiting.Clear();
		Waiting = 0;
	}

	/// <summary>Give the games the latest network.</summary>
	public void Publish( string folder )
	{
		version++;
		var weights = ppo.PolicyForGame().GetParameters();
		using var memory = new MemoryStream();
		using var w = new BinaryWriter( memory );
		w.Write( 0 );
		w.Write( version );
		w.Write( ppo.PolicySizes.Length );
		foreach ( var size in ppo.PolicySizes ) w.Write( size );
		w.Write( weights.Length );
		foreach ( var x in weights ) w.Write( x );
		w.Write( ppo.ForesightSizes.Length );
		if ( ppo.ForesightSizes.Length > 0 )
		{
			foreach ( var size in ppo.ForesightSizes ) w.Write( size );
			var ahead = ppo.ForesightForGame().GetParameters();
			w.Write( ahead.Length );
			foreach ( var x in ahead ) w.Write( x );
			foreach ( var x in ppo.InputScale.Spread ) w.Write( x );
		}
		w.Flush();
		var bytes = memory.ToArray();
		BitConverter.TryWriteBytes( bytes, bytes.Length );
		var path = Path.Combine( folder, $"net_{Name}.bin" );
		File.WriteAllBytes( path + ".new", bytes );
		File.Move( path + ".new", path, true );
	}

	public string Report( double seconds )
	{
		var speed = (total - reported) / Math.Max( seconds - lastReport, 0.1 );
		var line = $"{seconds / 60,5:0.0} min  {Name}: {total / 1e6:0.00} million decisions ({speed:N0} a second), reward {reward / Math.Max( rounds, 1 ):0.00} a round, {unsure:0.00} unsure"
			+ (ppo.ForesightSizes.Length > 0 ? $", foresees {ppo.Foresees:P0}" : "") + (ppo.Wonders > 0 ? $", guesses {ppo.Guesses:P0}" : "")
			+ string.Concat( notes.OrderBy( n => n.Key ).Select( n => $", {n.Key} {n.Value.Sum / n.Value.Count:0.##}" ) ) + (late > 0 ? $", {late:N0} too late" : "");
		(reported, lastReport, reward, rounds, late) = (total, seconds, 0, 0, 0);
		notes.Clear();
		return line;
	}

	/// <summary>Write the network as code, so it's part of the game from then on.</summary>
	public string Save( string folder )
	{
		Directory.CreateDirectory( folder );
		string Number( float x ) => x.ToString( "R", System.Globalization.CultureInfo.InvariantCulture ) + "f";
		string List( float[] all ) => string.Join( ", ", all.Select( x => Number( (float)Math.Round( x, 5 ) ) ) );
		var text = new NeuralNet( ppo.PolicySizes, ppo.Policy, ppo.Memory ).Save( out var scale );
		var (middle, spread) = ppo.InputScale;
		var path = Path.Combine( folder, Name + "Brain.cs" );
		// A short practice can come out worse than the last one, so that one's kept beside it
		if ( File.Exists( path ) ) File.Copy( path, path + ".before", true );
		var ahead = "";
		if ( ppo.ForesightSizes.Length > 0 )
		{
			var data = ppo.ForesightForGame().Save( out var aheadScale );
			ahead = $"\n\tpublic override int[] AheadSizes => [{string.Join( ", ", ppo.ForesightSizes )}];\n\tpublic override float AheadScale => {Number( aheadScale )};\n\tpublic override string AheadData => \"{data}\";";
		}
		var type = new string( Name.Where( char.IsLetterOrDigit ).ToArray() );
		File.WriteAllText( path, $$"""
			// Trained by s&brain {{SandbrainVersion.Current}}. Don't edit it: practise again instead.
			namespace Sandbrain;

			public sealed class {{type}}Brain : SavedBrain
			{
				public override string Name => "{{Name}}";
				public override int[] Sizes => [{{string.Join( ", ", ppo.PolicySizes )}}];
				public override int Memory => {{ppo.Memory}};
				public override float Scale => {{Number( scale )}};
				public override float[] Middle => [{{List( middle )}}];
				public override float[] Spread => [{{List( spread )}}];
				public override string Data => "{{text}}";{{ahead}}
			}

			""" );
		return path;
	}
}
