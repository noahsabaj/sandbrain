using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>One thing that's seen and how many numbers it takes, or one thing that's decided and how many options there are.</summary>
public readonly record struct Part( string Name, int Length )
{
	public static implicit operator Part( (string Name, int Length) x ) => new( x.Name, x.Length );
	public static implicit operator Part( int length ) => new( "", length );
	public override string ToString() => Name == "" ? $"{Length}" : $"{Name} {Length}";
}

/// <summary>
/// Everything a player sees, or everything they decide, in order. Write it as [("me", 2), ("coin", 2)]. It's written once, and goes
/// wherever the network goes, so one that was taught something else is never used by mistake. Parts can do without names, as in [2, 2],
/// but then all that can be checked is how many numbers there are.
/// </summary>
public sealed class Parts : IEnumerable<Part>
{
	readonly List<Part> all = new();

	/// <summary>How long each part is, where it starts, and how long all of them are together.</summary>
	public int[] Lengths { get; private set; } = [];
	public int[] Starts { get; private set; } = [];
	public int Total { get; private set; }

	public void Add( Part part )
	{
		if ( part.Name.Contains( ',' ) ) throw new ArgumentException( $"A name can't have a comma in it, and {part.Name} does" );
		all.Add( part );
		(Lengths, Starts) = ([.. Lengths, part.Length], [.. Starts, Total]);
		Total += part.Length;
	}

	public static implicit operator Parts( int length ) => [length];
	public IEnumerator<Part> GetEnumerator() => all.GetEnumerator();
	IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
	public override string ToString() => all.Count == 0 ? "nothing" : string.Join( ", ", all );

	/// <summary>The other way round.</summary>
	public static Parts From( string text )
	{
		Parts parts = [];
		if ( text is not ("" or "nothing") )
			foreach ( var part in text.Split( ", " ) ) parts.Add( (part[..Math.Max( 0, part.LastIndexOf( ' ' ) )], int.Parse( part[(part.LastIndexOf( ' ' ) + 1)..] )) );
		return parts;
	}

	/// <summary>What's different now from how it was, in words, or null if nothing is.</summary>
	public static string Difference( Parts was, Parts now )
	{
		bool Alike( Part a, Part b ) => a.Length == b.Length && (a.Name == b.Name || a.Name == "" || b.Name == "");
		bool IsLump( Parts x ) => x.all.Count == 1 && x.all[0].Name == "";
		if ( was.Total == now.Total && (IsLump( was ) || IsLump( now ) || (was.all.Count == now.all.Count && was.Zip( now, Alike ).All( x => x ))) ) return null;

		var changes = was.Where( w => w.Name != "" && now.all.All( n => n.Name != w.Name ) ).Select( w => $"{w.Name} is gone" )
			.Concat( now.Where( n => n.Name != "" && was.all.All( w => w.Name != n.Name ) ).Select( n => $"{n.Name} is new" ) )
			.Concat( was.SelectMany( w => now.Where( n => n.Name == w.Name && n.Name != "" && n.Length != w.Length ).Take( 1 ).Select( n => $"{n.Name} was {w.Length} and is {n.Length}" ) ) ).ToArray();
		return $"it was {was}, and now it's {now}" + (changes.Length > 0 ? $": {string.Join( ", ", changes )}" : was.Total == now.Total ? ", which isn't the same order" : "");
	}
}
