using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// A quick way to look at everything around. It learns the shape of the level once, as small cubes that each
/// know how far it is to the nearest solid one, so a line of sight can stride through empty space. That's many times
/// faster than asking the physics engine, and players look in a hundred directions at once.
/// </summary>
public sealed class Surroundings : GameObjectSystem<Surroundings>
{
	const int MostCubes = 12_000_000;
	const float Finest = 8f, Coarsest = 24f;

	/// <summary>The shape of a level. Copies of the same one share it.</summary>
	sealed class Shape
	{
		public float Size;
		public Vector3 Corner;
		public int X, Y, Z;

		/// <summary>For each cube, how many cubes away the nearest solid one is, or 0 if it's solid.</summary>
		public byte[] Room;

		/// <summary>For each solid cube, which of the colliders it belongs to.</summary>
		public ushort[] Whose;

		/// <summary>Which cube a place is in, or -1 if it's outside. The place is in cubes from the corner.</summary>
		[MethodImpl( MethodImplOptions.AggressiveInlining )]
		public int At( float x, float y, float z )
		{
			int i = (int)x, j = (int)y, k = (int)z;
			return (uint)i >= (uint)X || (uint)j >= (uint)Y || (uint)k >= (uint)Z ? -1 : (k * Y + j) * X + i;
		}
	}

	// Levels that somebody's still using, and the last few besides, in case they come round again
	static readonly Dictionary<long, WeakReference<Shape>> known = new();
	static readonly Queue<Shape> latest = new();

	Shape shape;
	Collider[] solid = [];
	BBox[] solidBounds = [];
	Rotation[] solidTurns = [];
	(Color Color, double Until)[] solidColors = [];
	readonly List<(Collider Collider, BBox Bounds)> moving = new();
	readonly Dictionary<GameObject, (Color Color, double Until)> colors = new();
	long mark = -1;
	double changed = -1000;
	bool wanted, settled;
	float sinceChecked = 1000f;
	double freshened = -1;
	int count, turn, components = -1;

	public Surroundings( Scene scene ) : base( scene ) => Listen( Stage.StartFixedUpdate, -2, Refresh, "Surroundings" );

	/// <summary>Everybody who can be seen and felt without having a collider.</summary>
	internal readonly List<Painted> Bodies = new();

	/// <summary>Goes up whenever the level's been learned again, so that anything known about it can be forgotten.</summary>
	internal int Learned { get; private set; }

	// --- Learning the level ---

	/// <summary>The scene's own time. During practice it goes by a thousand times as fast as usual, and <see cref="Time.Now"/> soon isn't fine enough.</summary>
	internal double Now { get; private set; }

	/// <summary>
	/// Somebody's about to look. Learning a level takes a moment and some memory, so it isn't done before that. Things that move are
	/// kept up with every tick.
	/// </summary>
	void Want()
	{
		if ( !wanted )
		{
			wanted = true;
			sinceChecked = 1000f;
			Check();
		}
		if ( freshened == Now ) return;
		freshened = Now;
		if ( components != Scene.Directory.ComponentCount )
		{
			components = Scene.Directory.ComponentCount;
			moving.Clear();
			moving.AddRange( Scene.GetAllComponents<Collider>().Where( c => IsPart( c, false ) ).Select( c => (c, default( BBox )) ) );
		}
		moving.RemoveAll( m => !m.Collider.IsValid() );
		for ( var i = 0; i < moving.Count; i++ ) moving[i] = (moving[i].Collider, moving[i].Collider.GetWorldBounds());
	}

	void Refresh()
	{
		if ( Scene.IsEditor ) return;
		Now += Time.Delta;
		if ( wanted ) Check();
	}

	void Check()
	{
		sinceChecked += Time.Delta;
		// Going through everything in the level takes a while, so what's new is only looked for once a second. Things that never move
		// hardly ever change, so if there are as many as before, a few of them are checked each time
		if ( sinceChecked >= 1f )
		{
			sinceChecked = 0f;
			var all = Scene.GetAllComponents<Collider>().ToArray();
			if ( shape is null || all.Length != count || !Unchanged() ) Learn( all );
			count = all.Length;
			foreach ( var gone in colors.Keys.Where( k => !k.IsValid() ).ToArray() ) colors.Remove( gone );
		}
	}

	static bool IsPart( Collider c, bool still ) => c.IsValid() && c.Active && c.Static == still && !c.IsTrigger;

	/// <summary>Look over some of the level, to see that it's still as it was. It gets round everything in about ten seconds.</summary>
	bool Unchanged()
	{
		if ( moving.Any( m => !IsPart( m.Collider, false ) ) ) return false;
		for ( var i = 0; i < Math.Min( solid.Length, solid.Length / 10 + 1 ); i++ )
		{
			turn = (turn + 1) % solid.Length;
			if ( !IsPart( solid[turn], true ) ) return false;
			var (now, then) = (solid[turn].GetWorldBounds(), solidBounds[turn]);
			if ( now.Mins.DistanceSquared( then.Mins ) + now.Maxs.DistanceSquared( then.Maxs ) > 0.01f || !solid[turn].WorldRotation.AlmostEqual( solidTurns[turn], 0.001f ) ) return false;
		}
		return true;
	}

	void Learn( Collider[] all )
	{
		moving.Clear();
		moving.AddRange( all.Where( c => IsPart( c, false ) ).Select( c => (c, c.GetWorldBounds()) ) );
		var still = all.Where( c => IsPart( c, true ) ).ToArray();
		var bounds = still.Select( c => c.GetWorldBounds() ).ToArray();
		var turns = still.Select( c => c.WorldRotation ).ToArray();
		var now = bounds.Aggregate( 17L, ( n, b ) => n * 31 + HashCode.Combine( (int)b.Mins.x, (int)b.Mins.y, (int)b.Mins.z, (int)b.Maxs.x, (int)b.Maxs.y, (int)b.Maxs.z ) );
		now = turns.Aggregate( now, ( n, r ) => n * 31 + HashCode.Combine( MathF.Round( r.x * 500f ), MathF.Round( r.y * 500f ), MathF.Round( r.z * 500f ), MathF.Round( r.w * 500f ) ) );
		var hasMap = all.Any( c => c is MapCollider && c.Active );
		if ( hasMap ) now++;
		if ( now == mark && (settled || Now - changed < Settles) && still.SequenceEqual( solid ) ) return;

		// They may be new ones that are just where the old ones were
		if ( now != mark ) (before, changed) = (changed, Now);
		(mark, solid, solidBounds, solidTurns) = (now, still, bounds, turns);
		Learned++;
		near.Clear();
		colors.Clear();
		solidColors = new (Color, double)[still.Length];

		// Maps have walls that aren't in any collider, so they're left to the physics engine. So is a level that keeps on changing, until it
		// has been still for a while, because learning it all over again each time would take longer than it saves
		(shape, settled) = (null, true);
		if ( hasMap || still.Length == 0 ) return;
		if ( known.TryGetValue( mark, out var held ) && held.TryGetTarget( out shape ) ) return;
		if ( changed - before < Settles && Now - changed < Settles ) { settled = false; return; }
		if ( (shape = Build()) is null ) return;
		foreach ( var old in known.Where( k => !k.Value.TryGetTarget( out _ ) ).Select( k => k.Key ).ToArray() ) known.Remove( old );
		known[mark] = new WeakReference<Shape>( shape );
		latest.Enqueue( shape );
		if ( latest.Count > 3 ) latest.Dequeue();
	}
	const double Settles = 3;
	double before = -1000;

	/// <summary>Very big levels are left to the physics engine.</summary>
	Shape Build()
	{
		if ( solid.Length is 0 or > ushort.MaxValue ) return null;
		var bounds = solidBounds.Aggregate( ( a, b ) => a.AddBBox( b ) );
		var s = new Shape { Size = Finest };
		while ( bounds.Size.x / s.Size * (bounds.Size.y / s.Size) * (bounds.Size.z / s.Size) > MostCubes ) s.Size *= 1.25f;
		if ( s.Size > Coarsest ) return null;

		s.Corner = bounds.Mins - s.Size;
		(s.X, s.Y, s.Z) = ((int)(bounds.Size.x / s.Size) + 3, (int)(bounds.Size.y / s.Size) + 3, (int)(bounds.Size.z / s.Size) + 3);
		(s.Room, s.Whose) = (new byte[s.X * s.Y * s.Z], new ushort[s.X * s.Y * s.Z]);

		// The outermost cubes are past the edge of everything, and a line that reaches one has left
		for ( var at = 0; at < s.Room.Length; at++ )
			s.Room[at] = at % s.X == 0 || at % s.X == s.X - 1 || at / s.X % s.Y == 0 || at / s.X % s.Y == s.Y - 1 || at < s.X * s.Y || at >= s.Room.Length - s.X * s.Y ? (byte)1 : byte.MaxValue;
		for ( var i = 0; i < solid.Length; i++ ) Fill( s, solid[i], solidBounds[i], (ushort)i );

		// Work out how much room there is around each cube, by passing over them forwards and then back
		var before = Enumerable.Range( 0, 13 ).Select( n => (n / 9 - 1) * s.X * s.Y + (n / 3 % 3 - 1) * s.X + n % 3 - 1 ).ToArray();
		for ( var pass = 1; pass >= -1; pass -= 2 )
			for ( var n = s.X * s.Y; n < s.Room.Length - s.X * s.Y; n++ )
			{
				var at = pass > 0 ? n : s.Room.Length - 1 - n;
				int best = s.Room[at];
				if ( best <= 1 ) continue;
				foreach ( var o in before ) best = Math.Min( best, s.Room[at + o * pass] + 1 );
				s.Room[at] = (byte)best;
			}
		return s;
	}

	/// <summary>Mark every cube whose middle is inside something. Anything thinner than a cube counts as being that thick, or lines could slip through it.</summary>
	static void Fill( Shape s, Collider c, BBox b, ushort whose )
	{
		var (box, place) = (c as BoxCollider, c.WorldTransform);
		var half = Vector3.Zero;
		if ( box is not null )
		{
			// How thick a turned wall has to be, so that going along one cube at a time can't miss it
			float Least( Vector3 way, float scale ) => s.Size * 0.5f * (MathF.Abs( way.x ) + MathF.Abs( way.y ) + MathF.Abs( way.z )) / MathF.Max( MathF.Abs( scale ), 1e-4f );
			half = new Vector3( MathF.Max( MathF.Abs( box.Scale.x ) * 0.5f, Least( place.Rotation.Forward, place.Scale.x ) ), MathF.Max( MathF.Abs( box.Scale.y ) * 0.5f, Least( place.Rotation.Left, place.Scale.y ) ), MathF.Max( MathF.Abs( box.Scale.z ) * 0.5f, Least( place.Rotation.Up, place.Scale.z ) ) );
		}
		b = b.Grow( s.Size * 0.87f );
		int First( float x, float corner ) => Math.Max( 0, (int)MathF.Ceiling( (x - corner) / s.Size - 0.5f ) );
		int Last( float x, float corner, int count ) => Math.Min( count - 1, (int)MathF.Floor( (x - corner) / s.Size - 0.5f ) );
		var skip = 0;
		bool Inside( Vector3 middle )
		{
			if ( box is null )
			{
				// Asking takes a while, so when the nearest part is a long way off, everything on the way there can be left out
				var away = c.FindClosestPoint( middle ).Distance( middle ) / s.Size;
				skip = Math.Max( 0, (int)(away - 0.71f) );
				return away < 0.707f;
			}
			var local = place.PointToLocal( middle ) - box.Center;
			bool Within( float at, float half ) => at > -half && at <= half * 1.001f;
			return Within( local.x, half.x ) && Within( local.y, half.y ) && Within( local.z, half.z );
		}
		for ( var z = First( b.Mins.z, s.Corner.z ); z <= Last( b.Maxs.z, s.Corner.z, s.Z ); z++ )
			for ( var y = First( b.Mins.y, s.Corner.y ); y <= Last( b.Maxs.y, s.Corner.y, s.Y ); y++ )
				for ( var x = First( b.Mins.x, s.Corner.x ); x <= Last( b.Maxs.x, s.Corner.x, s.X ); x++ )
					if ( !Inside( s.Corner + new Vector3( x + 0.5f, y + 0.5f, z + 0.5f ) * s.Size ) ) x += skip;
					else
						(s.Room[s.At( x, y, z )], s.Whose[s.At( x, y, z )]) = (0, whose);
	}

	// --- Looking ---

	/// <summary>One of the directions somebody's looking in. Distances are in cubes, going one along the way it's mostly heading for each step.</summary>
	struct Line
	{
		public float X, Y, Z, Begin, End, Scale;
	}
	Line[] lines = [];
	readonly List<GameObject> others = new();

	/// <summary>
	/// Look in many directions at once, which is several times faster than one after another. It's right to within a cube or so.
	/// </summary>
	/// <param name="ways">The directions, each with a length of 1.</param>
	/// <param name="self">Something to look straight through, if it can move.</param>
	/// <param name="far">How far it is in each of them, or a very long way if there's nothing within range.</param>
	/// <param name="whose">What was there: a number to give to <see cref="ThingAt"/> before the next look, or -1.</param>
	public void LookAround( Vector3 from, ReadOnlySpan<Vector3> ways, float range, GameObject self, Span<float> far, Span<int> whose )
		=> LookAround( from, ways, range, [], self, far, whose );

	/// <param name="ranges">How far to look in each direction, if it isn't the same in all of them. None can be more than the range.</param>
	void LookAround( Vector3 from, ReadOnlySpan<Vector3> ways, float range, ReadOnlySpan<float> ranges, GameObject self, Span<float> far, Span<int> whose )
	{
		Want();
		far.Fill( float.MaxValue );
		whose.Fill( -1 );
		others.Clear();

		// Very close to something, the cube they're in may count as solid, and they'd see nothing else
		if ( shape is null || (shape.At( (from.x - shape.Corner.x) / shape.Size, (from.y - shape.Corner.y) / shape.Size, (from.z - shape.Corner.z) / shape.Size ) is >= 0 and var mine && shape.Room[mine] == 0) )
		{
			for ( var i = 0; i < ways.Length; i++ ) Ask( Scene.Trace.Ray( from, from + ways[i] * (ranges.IsEmpty ? range : ranges[i]) ), i, far, whose );
			return;
		}

		var (s, n, start) = (shape, ways.Length, (from - shape.Corner) / shape.Size);
		var outside = s.At( start.x, start.y, start.z ) < 0 || start.x < 0f || start.y < 0f || start.z < 0f;
		if ( lines.Length < n + 8 ) lines = new Line[n + 8];
		for ( var i = 0; i < n; i++ )
		{
			var way = ways[i];
			var stretch = MathF.Max( MathF.Abs( way.x ), MathF.Max( MathF.Abs( way.y ), MathF.Abs( way.z ) ) );
			var over = 1f / stretch;
			lines[i] = new Line { X = way.x * over, Y = way.y * over, Z = way.z * over, End = (ranges.IsEmpty ? range : ranges[i]) / s.Size * stretch, Scale = s.Size * over };
			if ( outside ) Enter( s, start, ref lines[i] );
		}

		// Past the last are some that are over before they begin
		for ( var i = n; i < n + 8; i++ ) lines[i].End = -1f;

		// Each step has to wait for the one before, so four lines are followed at a time, and the processor gets on with the others
		// while it's waiting. Whenever one of them ends, the next takes its place
		int a = 0, b = 1, c = 2, d = 3, next = 4;
		float ta = lines[0].Begin, tb = lines[1].Begin, tc = lines[2].Begin, td = lines[3].Begin;
		while ( a < n || b < n || c < n || d < n )
		{
			int ra = Room( s, start, in lines[a], ta ), rb = Room( s, start, in lines[b], tb ), rc = Room( s, start, in lines[c], tc ), rd = Room( s, start, in lines[d], td );
			if ( ra > 0 ) ta += Stride( ra ); else if ( a < n ) End( ref a, ref ta, ra, far, whose );
			if ( rb > 0 ) tb += Stride( rb ); else if ( b < n ) End( ref b, ref tb, rb, far, whose );
			if ( rc > 0 ) tc += Stride( rc ); else if ( c < n ) End( ref c, ref tc, rc, far, whose );
			if ( rd > 0 ) td += Stride( rd ); else if ( d < n ) End( ref d, ref td, rd, far, whose );
		}
		static int Stride( int room ) => room > 2 ? room - 1 : 1;
		void End( ref int line, ref float t, int room, Span<float> far, Span<int> whose )
		{
			if ( room == 0 ) (far[line], whose[line]) = (t * lines[line].Scale, s.Whose[Cube( s, start, in lines[line], t )]);
			line = next++;
			t = lines[line].Begin;
		}

		// Things that move aren't in there, so the physics engine is asked, but only in directions where one of them might be in the way
		about.Clear();
		foreach ( var (collider, bounds) in moving )
		{
			var (towards, radius) = (bounds.Center - from, bounds.Size.Length * 0.5f);
			if ( towards.LengthSquared > (range + radius) * (range + radius) || !collider.IsValid() || collider.GameObject == self || collider.GameObject.IsAncestor( self ) ) continue;
			about.Add( (towards, radius, towards.LengthSquared - radius * radius) );
		}
		for ( var i = 0; i < n && about.Count > 0; i++ )
		{
			var limit = MathF.Min( far[i], ranges.IsEmpty ? range : ranges[i] );
			foreach ( var (towards, radius, beyond) in about )
			{
				var along = towards.Dot( ways[i] );
				if ( along < -radius || along - radius > limit || beyond > along * along ) continue;
				Ask( Scene.Trace.Ray( from, from + ways[i] * limit ).IgnoreStatic(), i, far, whose );
				break;
			}
		}

		void Ask( SceneTrace trace, int i, Span<float> far, Span<int> whose )
		{
			var hit = trace.IgnoreGameObjectHierarchy( self ).Run();
			if ( !hit.Hit || hit.Distance >= far[i] ) return;
			others.Add( hit.GameObject );
			(far[i], whose[i]) = (hit.Distance, -1 - others.Count);
		}
	}

	readonly List<(Vector3 Towards, float Radius, float Beyond)> about = new();

	/// <summary>Start a line where it comes into the level, for somebody who's outside it or above it. It's over at once if it never does.</summary>
	static void Enter( Shape s, Vector3 start, ref Line line )
	{
		var (first, last) = (0f, line.End);
		void Between( float at, float way, float size )
		{
			if ( MathF.Abs( way ) < 1e-7f )
			{
				if ( at < 0f || at >= size ) last = -1f;
				return;
			}
			var (a, b) = (-at / way, (size - at) / way);
			(first, last) = (MathF.Max( first, MathF.Min( a, b ) ), MathF.Min( last, MathF.Max( a, b ) ));
		}
		Between( start.x, line.X, s.X );
		Between( start.y, line.Y, s.Y );
		Between( start.z, line.Z, s.Z );
		if ( last < first ) line.End = -1f;
		else line.Begin = first > 0f ? first + 0.001f : 0f;
	}

	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	static int Cube( Shape s, Vector3 start, in Line line, float t ) => s.At( start.x + line.X * t, start.y + line.Y * t, start.z + line.Z * t );

	/// <summary>How much room there is at some point along a line, 0 if it's solid, or -1 if the line's over.</summary>
	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	static int Room( Shape s, Vector3 start, in Line line, float t )
	{
		var at = t > line.End ? -1 : Cube( s, start, in line, t );
		return at < 0 ? -1 : s.Room[at];
	}

	/// <summary>What <see cref="LookAround"/> found.</summary>
	public GameObject ThingAt( int whose ) => whose < -1 ? others[-2 - whose] : whose >= 0 && solid[whose].IsValid() ? solid[whose].GameObject : null;
	internal Color ColorAt( int whose )
	{
		// Finding out what colour something is takes a while, and it doesn't often change, so it's only looked at again after a second
		if ( whose >= 0 )
		{
			ref var known = ref solidColors[whose];
			if ( Now >= known.Until ) known = (Painted.Look( solid[whose].IsValid() ? solid[whose].GameObject : null ), Now + 1);
			return known.Color;
		}
		if ( ThingAt( whose ) is not { } thing ) return Color.Gray;
		if ( !colors.TryGetValue( thing, out var color ) || Now >= color.Until ) colors[thing] = color = (Painted.Look( thing ), Now + 1);
		return color.Color;
	}

	/// <summary>How far it is to the first thing in one direction, or a very long way if there's nothing within range.</summary>
	/// <param name="what">What it was.</param>
	public float Look( Vector3 from, Vector3 way, float range, GameObject self, out GameObject what )
	{
		Span<float> far = stackalloc float[1];
		Span<int> whose = stackalloc int[1];
		LookAround( from, [way], range, self, far, whose );
		what = ThingAt( whose[0] );
		return far[0];
	}

	/// <summary>Whether there's nothing between two places, apart from whoever's at each end.</summary>
	public bool Clear( Vector3 from, Vector3 to, GameObject self = null, GameObject other = null )
	{
		var distance = from.Distance( to );
		if ( distance < 1f ) return true;
		Span<float> far = stackalloc float[1];
		Span<int> whose = stackalloc int[1];
		LookAround( from, [(to - from) / distance], distance, self, far, whose );
		return IsClear( from, to, distance, far[0], whose[0], self, other );
	}

	/// <summary>What to make of what was found on the way to something.</summary>
	bool IsClear( Vector3 from, Vector3 to, float distance, float far, int whose, GameObject self, GameObject other )
	{
		if ( far >= distance || AreOne( ThingAt( whose ), other ) ) return true;
		if ( whose < 0 || distance - far > shape.Size * 3f ) return false;

		// Cubes aren't good enough to tell whether something's lying on the floor or under it
		var hit = Scene.Trace.Ray( from, to ).IgnoreGameObjectHierarchy( self ).Run();
		return !hit.Hit || AreOne( hit.GameObject, other );
	}

	static bool AreOne( GameObject what, GameObject other ) => other.IsValid() && what.IsValid() && (what == other || what.IsAncestor( other ) || other.IsAncestor( what ));

	/// <summary>Whether there's nothing in the way of each of several things, which is quicker than asking about one after another.</summary>
	internal void Clear( Vector3 from, ReadOnlySpan<Vector3> to, ReadOnlySpan<GameObject> others, GameObject self, Span<bool> clear )
	{
		var n = to.Length;
		if ( n == 0 ) return;
		if ( many.Far.Length < n ) many = (new Vector3[n * 2], new float[n * 2], new float[n * 2], new int[n * 2]);
		var most = 0f;
		for ( var i = 0; i < n; i++ )
		{
			var distance = MathF.Max( from.Distance( to[i] ), 0.001f );
			(many.Ways[i], many.Ranges[i]) = ((to[i] - from) / distance, distance);
			most = MathF.Max( most, distance );
		}
		LookAround( from, many.Ways.AsSpan( 0, n ), most, many.Ranges.AsSpan( 0, n ), self, many.Far.AsSpan( 0, n ), many.Whose.AsSpan( 0, n ) );
		for ( var i = 0; i < n; i++ )
			clear[i] = many.Ranges[i] < 1f || IsClear( from, to[i], many.Ranges[i], many.Far[i], many.Whose[i], self, others[i] );
	}
	(Vector3[] Ways, float[] Ranges, float[] Far, int[] Whose) many = ([], [], [], []);

	// --- Moving about ---

	// For each part of the level, whatever's close enough to matter there
	const float Tile = 64f, Reach = 48f;
	readonly Dictionary<Vector3Int, (BBox Bounds, bool IsBox)[]> near = new();

	(BBox Bounds, bool IsBox)[] Near( Vector3 at )
	{
		var tile = new Vector3Int( (int)MathF.Floor( at.x / Tile ), (int)MathF.Floor( at.y / Tile ), (int)MathF.Floor( at.z / Tile ) );
		if ( near.TryGetValue( tile, out var some ) ) return some;
		var corner = new Vector3( tile.x, tile.y, tile.z ) * Tile;
		var around = new BBox( corner - Reach, corner + Tile + Reach );

		// A box that isn't turned fills its bounds exactly
		return near[tile] = solid.Zip( solidBounds ).Where( x => x.Second.Overlaps( around ) && x.First.IsValid() )
			.Select( x => (x.Second, x.First is BoxCollider box && (box.Scale * box.WorldTransform.Scale - x.Second.Size).Length < 0.1f) ).ToArray();
	}

	/// <summary>The way out of a box from its nearest point to somewhere.</summary>
	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	static Vector3 Gap( BBox b, Vector3 at ) => at - new Vector3( at.x.Clamp( b.Mins.x, b.Maxs.x ), at.y.Clamp( b.Mins.y, b.Maxs.y ), at.z.Clamp( b.Mins.z, b.Maxs.z ) );

	/// <summary>
	/// How far it is to the nearest solid thing in any direction. If that's further than somebody's about to move, there's no need
	/// to check whether they'd bump into anything. It's exact for boxes that aren't turned, and for anything else it may say less than
	/// there really is. While there are things that move, it's always 0.
	/// </summary>
	/// <param name="upTo">Don't look any further than this, up to 48.</param>
	public float Room( Vector3 at, float upTo = Reach )
	{
		Want();
		if ( shape is null || moving.Count > 0 ) return 0f;
		var best = MathF.Min( upTo, Reach );
		best *= best;
		foreach ( var (b, _) in Near( at ) ) best = MathF.Min( best, Gap( b, at ).LengthSquared );
		return MathF.Sqrt( best );
	}

	/// <summary>
	/// How far a ball gets before it touches something, for walking about without troubling the physics engine. It's exact, but only
	/// for short moves among boxes that aren't turned or moving. It returns false for anything else, and then you'll have to use a trace.
	/// </summary>
	/// <param name="fraction">How much of the move it managed, from 0 to 1.</param>
	/// <param name="normal">Which way whatever stopped it is facing.</param>
	public bool Sweep( Vector3 from, Vector3 move, float radius, out float fraction, out Vector3 normal )
	{
		Want();
		(fraction, normal) = (1f, default);
		var length = move.Length;
		if ( shape is null || moving.Count > 0 || length + radius > Reach ) return false;
		if ( length < 1e-5f ) return true;
		var (way, first) = (move / length, length);
		foreach ( var (b, isBox) in Near( from ) )
		{
			// Go as far as it would take if the gap kept closing as fast as it is now. It can only close slower than that, because boxes
			// are convex, so this never goes too far, and it gets there in a few steps
			var t = 0f;
			for ( var step = 0; step < 12 && t < first; step++ )
			{
				var gap = Gap( b, from + way * t );
				var distance = gap.Length;
				var closing = distance > 0.0001f ? -gap.Dot( way ) / distance : 1f;
				if ( closing <= 0f ) break;
				if ( distance - radius > 0.005f )
				{
					t += (distance - radius) / closing;
					continue;
				}
				if ( !isBox ) return false;
				(first, normal) = (t, distance > 0.0001f ? gap / distance : -way);
				break;
			}
		}
		fraction = first / length;
		return true;
	}

	/// <summary>Whether they're standing on something level, with nothing to trip over.</summary>
	internal bool Level( Vector3 feet, float radius )
	{
		Want();
		if ( shape is not { } s || moving.Count > 0 ) return false;
		bool Solid( float x, float y, float z )
		{
			var at = (feet + new Vector3( x, y, z * s.Size ) - s.Corner) / s.Size;
			return s.At( at.x, at.y, at.z ) is >= 0 and var cube && s.Room[cube] == 0;
		}
		bool Fine( float x, float y ) => Solid( x, y, -0.6f ) && !Solid( x, y, 0.6f );
		return Fine( 0f, 0f ) && Fine( radius, 0f ) && Fine( -radius, 0f ) && Fine( 0f, radius ) && Fine( 0f, -radius );
	}

	// --- Finding things ---

	/// <summary>Something with a tag that somebody's looking out for.</summary>
	internal sealed class Marked
	{
		public GameObject Thing;
		public Vector3 Middle;
		public float Height;
		public bool Still, Measured;

		/// <summary>How it's moving, from where it was the last time anybody looked.</summary>
		public Vector3 Moving, Was;
		public double When = -1;
	}

	sealed class Marks
	{
		public readonly List<Marked> All = new(), Here = new();
		public double Searched = -1, Checked = -1;
		public int Among;
	}
	readonly Dictionary<string, Marks> marks = new();

	/// <summary>
	/// Everything with a tag, and where it is. Finding them all means going through the whole scene, so that's only done when something's
	/// been added to it or taken away, or every couple of seconds. One that loses its tag, or gets it back, is noticed straight away.
	/// </summary>
	internal List<Marked> Tagged( string tag )
	{
		if ( !marks.TryGetValue( tag, out var m ) ) marks[tag] = m = new();

		// Several people often look at the same moment, and it's the same for all of them
		if ( m.Checked == Now ) return m.Here;
		if ( m.Searched < 0 || Now - m.Searched > 2 || (Now - m.Searched > 0.5 && m.Among != Scene.Directory.GameObjectCount) || m.All.Any( x => !x.Thing.IsValid() ) )
		{
			(m.Searched, m.Among) = (Now, Scene.Directory.GameObjectCount);
			var all = Scene.FindAllWithTag( tag ).ToHashSet();
			m.All.RemoveAll( x => !all.Contains( x.Thing ) );
			foreach ( var thing in all )
			{
				var one = m.All.Find( x => x.Thing == thing );
				if ( one is null ) m.All.Add( one = new Marked { Thing = thing } );
				(one.Still, one.Measured) = (thing.Components.Get<Collider>() is { Static: true }, false);
			}
		}

		m.Checked = Now;
		m.Here.Clear();
		foreach ( var x in m.All )
		{
			if ( !x.Thing.Active || !x.Thing.Tags.Has( tag ) || (x.Thing.Parent is { } parent && parent.Tags.Has( tag )) ) continue;
			if ( !x.Still || !x.Measured )
			{
				var bounds = x.Thing.GetBounds();
				var (at, gone) = (x.Thing.WorldPosition, (float)(Now - x.When));
				// Nothing goes as fast as something that's just been put somewhere else
				x.Moving = x.When < 0 || (at - x.Was) / gone is not { Length: < 5000f } moving ? default : moving;
				(x.Was, x.When) = (at, Now);
				(x.Middle, x.Height, x.Measured) = (bounds.Size.Length < 1f ? x.Thing.WorldPosition + Vector3.Up * 36f : bounds.Center, bounds.Size.z, true);
			}
			m.Here.Add( x );
		}
		return m.Here;
	}
}
