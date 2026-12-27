using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Sandbrain;

/// <summary>
/// A throwaway copy of a game with the tester put in it, so the game itself never has to be touched. Reading
/// its code on the way shows which buttons it uses.
/// </summary>
sealed partial class Copy
{
	public string Project { get; }
	public string Title { get; }
	public List<Button> Buttons { get; } = new();
	public HashSet<string> Types { get; } = new();
	public HashSet<string> Readers { get; } = new();

	/// <summary>The names of its files of code.</summary>
	public HashSet<string> Files { get; } = new();

	static readonly string[] folders = ["Assets", "Code", "code", "Libraries", "Localization", "ProjectSettings", ".sbox"];

	/// <summary>Buttons that move or look, which the tester works separately, and ones that only open menus.</summary>
	static readonly string[] separate = ["forward", "backward", "left", "right", "menu", "chat", "voice", "view"];
	static readonly string[] onTheMove = ["jump", "run", "duck", "walk", "sprint", "crouch"];

	/// <summary>The buttons that s&box's player controller reads, and the key for each.</summary>
	static readonly (string Name, string Key)[] controllers = [("Jump", "space"), ("Run", "shift"), ("Duck", "ctrl"), ("Use", "e")];

	[GeneratedRegex( @"(?<![\w.])(?:(?:global::)?Sandbox\.)?Input\.(Down|Pressed|Released|SetAction|Clear|ReleaseActions?|ClearActions)(?=\s*\()" )]
	private static partial Regex ReadsButton();
	[GeneratedRegex( @"(?<![\w.])(?:(?:global::)?Sandbox\.)?Input\.Keyboard\.(Down|Pressed|Released)(?=\s*\()" )]
	private static partial Regex ReadsKey();
	[GeneratedRegex( @"\bInput\.(Keyboard\.)?(Down|Pressed|Released)\s*\(\s*""([^""]+)""" )]
	private static partial Regex NamesButton();
	[GeneratedRegex( @"\b(?:class|struct|record)\s+(\w+)" )]
	private static partial Regex NamesType();
	[GeneratedRegex( @"^\s*namespace\s+Sandbrain\s*[;{]", RegexOptions.Multiline )]
	private static partial Regex IsSandbrain();

	public Copy( string project, string to )
	{
		var from = Path.GetDirectoryName( project );
		var about = JsonNode.Parse( File.ReadAllText( project ) );
		Title = (string)about["Title"] ?? (string)about["Ident"];
		about["Ident"] = (string)about["Ident"] + "_playtest";

		// Code that's compiled for debugging can be many times slower, and nobody's going to debug this
		if ( about["Metadata"] is JsonObject metadata )
		{
			if ( metadata["Compiler"] is not JsonObject ) metadata["Compiler"] = new JsonObject();
			metadata["Compiler"]["ReleaseMode"] = "Release";
		}
		Directory.CreateDirectory( to );
		foreach ( var old in Directory.GetFiles( to, "*.sbproj" ) ) File.Delete( old );
		Project = Path.Combine( to, Path.GetFileName( project ) );
		File.WriteAllText( Project, about.ToJsonString() );

		var known = Actions( Path.Combine( from, "ProjectSettings", "Input.config" ) );
		var held = new HashSet<string>( StringComparer.OrdinalIgnoreCase );
		var used = new HashSet<string>( StringComparer.OrdinalIgnoreCase );
		var installed = Resources();
		var wanted = new HashSet<string>( StringComparer.OrdinalIgnoreCase );
		foreach ( var folder in folders.Select( f => Path.Combine( from, f ) ).Where( Directory.Exists ).DistinctBy( f => new DirectoryInfo( f ).FullName.ToLowerInvariant() ) )
			foreach ( var file in Directory.EnumerateFiles( folder, "*", SearchOption.AllDirectories ) )
			{
				var relative = Path.GetRelativePath( from, file );
				var parts = relative.Split( Path.DirectorySeparatorChar );
				if ( parts.Contains( "obj" ) || parts.Contains( "bin" ) || parts.Contains( ".git" ) || (parts[0] == ".sbox" && parts.ElementAtOrDefault( 1 ) == "build") ) continue;
				var target = Path.Combine( to, relative );
				wanted.Add( target );
				Directory.CreateDirectory( Path.GetDirectoryName( target ) );
				if ( Path.GetExtension( file ) is not (".cs" or ".razor") )
				{
					var (now, before) = (new FileInfo( file ), new FileInfo( target ));
					if ( !before.Exists || before.Length != now.Length || before.LastWriteTimeUtc != now.LastWriteTimeUtc ) File.Copy( file, target, true );
					if ( file.EndsWith( ".scene" ) || file.EndsWith( ".prefab" ) ) FindNames( File.ReadAllText( file ) );
					continue;
				}

				// The game may have an older s&brain of its own, in files with other names. Everyone gets the same one
				var code = File.ReadAllText( file );
				if ( IsSandbrain().IsMatch( code ) ) { wanted.Remove( target ); continue; }
				Read( code, file );
				File.WriteAllText( target, ReadsKey().Replace( ReadsButton().Replace( code, "global::Sandbrain.Keys.$1" ), "global::Sandbrain.Keys.Keyboard$1" ) );
			}

		var codeFolder = Directory.Exists( Path.Combine( to, "Code" ) ) ? "Code" : "code";
		foreach ( var (name, text) in installed )
		{
			var target = Path.Combine( to, codeFolder, "SandbrainPlaytest", name );
			Directory.CreateDirectory( Path.GetDirectoryName( target ) );
			File.WriteAllText( target, text );
			wanted.Add( target );
		}
		foreach ( var folder in folders.Select( f => Path.Combine( to, f ) ).Where( Directory.Exists ) )
			foreach ( var file in Directory.GetFiles( folder, "*", SearchOption.AllDirectories ) )
				if ( !wanted.Contains( file ) && (file.EndsWith( ".cs" ) || file.EndsWith( ".razor" ) || file.EndsWith( ".scene" )) ) File.Delete( file );

		foreach ( var name in used.Where( n => !separate.Contains( n.ToLowerInvariant() ) ).OrderBy( n => n ) )
		{
			// All of them but jumping are held for as long as they're wanted
			var moving = onTheMove.Contains( name.ToLowerInvariant() );
			Buttons.Add( new Button { Name = name, Key = name.StartsWith( "key:" ) ? name[4..] : known.GetValueOrDefault( name ), Hold = held.Contains( name ) || (moving && !name.Equals( "jump", StringComparison.OrdinalIgnoreCase )), WhileMoving = moving } );
		}

		void Read( string code, string file )
		{
			Files.Add( Path.GetFileName( file ) );
			foreach ( Match m in NamesType().Matches( code ) )
			{
				Types.Add( m.Groups[1].Value );
				if ( code.Contains( "Input." ) ) Readers.Add( m.Groups[1].Value );
			}
			if ( file.EndsWith( ".razor" ) ) Types.Add( Path.GetFileNameWithoutExtension( file ) );
			foreach ( Match m in NamesButton().Matches( code ) )
			{
				var name = m.Groups[1].Success ? "key:" + m.Groups[3].Value : m.Groups[3].Value;
				used.Add( name );
				if ( m.Groups[2].Value != "Pressed" ) held.Add( name );
			}
			FindNames( code );
			if ( code.Contains( "PlayerController" ) ) UsesController();
		}

		// Buttons can also be named in a component's settings, or kept in a variable
		void FindNames( string text )
		{
			foreach ( var name in known.Keys )
				if ( text.Contains( $"\"{name}\"", StringComparison.OrdinalIgnoreCase ) && !used.Contains( name ) ) { used.Add( name ); held.Add( name ); }
			if ( text.Contains( "Sandbox.PlayerController" ) ) UsesController();
		}

		void UsesController()
		{
			foreach ( var (name, _) in controllers ) used.Add( name );
			held.Add( "Use" );
		}
	}

	/// <summary>The game's own list of buttons, and the key for each.</summary>
	static Dictionary<string, string> Actions( string config )
	{
		var all = controllers.ToDictionary( c => c.Name, c => c.Key, StringComparer.OrdinalIgnoreCase );
		if ( File.Exists( config ) && JsonNode.Parse( File.ReadAllText( config ) )?["Actions"] is JsonArray names )
			foreach ( var a in names )
				if ( (string)a["Name"] is { Length: > 2 } name ) all[name] = (string)a["KeyboardCode"];
		return all;
	}

	/// <summary>The parts of s&brain that go in the game.</summary>
	static Dictionary<string, string> Resources()
	{
		var all = typeof( Copy ).Assembly;
		return all.GetManifestResourceNames().Where( n => n.StartsWith( "game/" ) ).ToDictionary( n => n[5..], n =>
		{
			using var r = new StreamReader( all.GetManifestResourceStream( n ) );
			return r.ReadToEnd();
		} );
	}
}
