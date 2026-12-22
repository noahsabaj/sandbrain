using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Notices when something happens, in any game, by watching what its components say about themselves:
/// a door's IsOpen, the round's State, the score. Something it's never seen before is worth finding out about.
/// </summary>
internal sealed class Facts
{
	const int TooMany = 40;

	sealed class Member
	{
		public string Name;
		public Type Type;

		/// <summary>It's set in the editor, so it isn't expected to change.</summary>
		public bool IsSetting;
		/// <summary>The enum it's a list of, if it is one.</summary>
		public Type Holds;
		public Func<object, object> Read;
		public readonly HashSet<string> Values = new();
	}

	readonly HashSet<string> types;
	readonly Dictionary<Type, Member[]> members = new();

	/// <summary>How many plays have seen each thing happen.</summary>
	public readonly Dictionary<string, int> Seen = new();

	public Facts( IEnumerable<string> types ) => this.types = new( types );

	public bool IsTheGames( Type type ) => types.Contains( type.Name );

	Member[] For( Type type )
	{
		if ( members.TryGetValue( type, out var known ) )
			return known;
		var about = TypeLibrary.GetType( type );
		if ( about is null || !IsTheGames( type ) )
			return members[type] = [];
		var all = new List<Member>();
		foreach ( var p in about.Properties )
			if ( p.CanRead && p.IsGetMethodPublic && !p.IsStatic && !p.IsIndexer && IsTheGames( p.DeclaringType?.TargetType ?? typeof( object ) ) && Readable( p.PropertyType ) )
				all.Add( new Member { Name = $"{type.Name}.{p.Name}", Type = p.PropertyType, Read = p.GetValue, IsSetting = p.HasAttribute<PropertyAttribute>() } );
		foreach ( var f in about.Fields )
			if ( f.IsPublic && !f.IsStatic && IsTheGames( f.DeclaringType?.TargetType ?? typeof( object ) ) && Readable( f.FieldType ) )
				all.Add( new Member { Name = $"{type.Name}.{f.Name}", Type = f.FieldType, Read = f.GetValue, IsSetting = f.HasAttribute<PropertyAttribute>() } );
		return members[type] = all.ToArray();
	}

	static bool Simple( Type t ) => t == typeof( bool ) || t == typeof( int ) || t == typeof( byte ) || t == typeof( long ) || t == typeof( string ) || t.IsEnum;
	static bool Readable( Type t ) => Simple( t ) || t.IsAssignableTo( typeof( IEnumerable ) );

	/// <summary>Everything that's true right now.</summary>
	public void Look( Scene scene, HashSet<string> now )
	{
		now.Clear();
		var counts = new Dictionary<string, int>();
		foreach ( var c in scene.GetAllComponents<Component>() )
		{
			if ( !c.IsValid() || !c.Active || !IsTheGames( c.GetType() ) )
				continue;
			var name = c.GetType().Name;
			counts[name] = counts.GetValueOrDefault( name ) + 1;
			foreach ( var m in For( c.GetType() ) )
			{
				object value;
				try { value = m.Read( c ); }
				catch ( Exception ) { continue; }
				foreach ( var text in Say( value, m ) )
				{
					// Things that are always changing, like clocks, aren't news
					if ( m.Values.Count < TooMany ) m.Values.Add( text );
					if ( m.Values.Count < TooMany ) now.Add( $"{m.Name} = {text}" );
				}
			}
		}
		foreach ( var (name, count) in counts )
			now.Add( $"{name} count = {count}" );
	}

	static IEnumerable<string> Say( object value, Member m )
	{
		switch ( value )
		{
			case null: yield break;
			case bool b: yield return b ? "true" : "false"; break;
			case string s:
				if ( s.Length > 0 ) yield return $"\"{new string( s.Take( 70 ).Select( c => char.IsDigit( c ) ? '#' : c ).ToArray() )}\"";
				break;
			case Enum e: yield return e.ToString(); break;
			case int or byte or long:
				var n = Convert.ToInt64( value );
				yield return Math.Abs( n ) <= 30 ? n.ToString() : $"about {Math.Sign( n ) * (1L << (int)Math.Log2( Math.Abs( n ) ))}";
				break;
			case IEnumerable all:
				var (count, on, isFlags) = (0, 0, false);
				var kinds = new HashSet<string>();
				foreach ( var x in all )
				{
					if ( ++count > 200 ) break;
					if ( x is bool flag ) { isFlags = true; if ( flag ) on++; }
					else if ( x is Enum kind ) { m.Holds = kind.GetType(); kinds.Add( kind.ToString() ); }
				}
				if ( isFlags ) yield return $"{on} on";
				else if ( kinds.Count > 0 ) foreach ( var kind in kinds ) yield return $"some {kind}";
				else yield return $"{count} in it";
				break;
		}
	}

	/// <summary>How surprising it is, from 1 for something new to nearly 0 for something that always happens.</summary>
	public float Surprise( string fact )
	{
		var member = fact[..fact.IndexOf( " = " )];
		var alike = 0;
		foreach ( var all in members.Values )
			foreach ( var m in all )
				if ( m.Name == member ) alike = m.Values.Count;
		return 1f / MathF.Sqrt( 1f + Seen.GetValueOrDefault( fact ) ) / (1f + alike / 6f);
	}

	/// <summary>Each state the game's enums could be in, whether or not it's been seen.</summary>
	public IEnumerable<string> CouldBe()
	{
		foreach ( var all in members.Values )
			foreach ( var m in all )
			{
				if ( m.IsSetting ) continue;
				if ( m.Type.IsEnum )
					foreach ( var name in Enum.GetNames( m.Type ) ) yield return $"{m.Name} = {name}";
				else if ( m.Holds is not null )
					foreach ( var name in Enum.GetNames( m.Holds ) ) yield return $"{m.Name} = some {name}";
				else if ( m.Type == typeof( bool ) )
				{
					yield return $"{m.Name} = true";
					yield return $"{m.Name} = false";
				}
			}
	}
}
