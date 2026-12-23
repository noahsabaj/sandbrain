using System;
using System.Collections.Generic;
using System.Linq;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Everywhere a player can stand, found by trying to walk outwards from where they start. The tester
/// uses it to get about and to see where it hasn't been, and it's the map in the report.
/// </summary>
internal sealed class Ground
{
	public const float Cell = 32f;
	const float Step = 18f, LongestDrop = 600f;
	const int Most = 40000;

	public sealed class Spot
	{
		public int Number;
		public Vector3 Position;
		public readonly List<Way> Ways = new();

		/// <summary>Plays that have been here, times they set out for here and gave up, and times they arrived.</summary>
		public int Visits, Tries, Arrivals;
		public float Seconds;

		/// <summary>Things that happened here, and the button that seemed to do it.</summary>
		public readonly Dictionary<string, string> Leads = new();

		// For finding the way
		public float Far;
		public Spot From;
		public bool Done;
	}

	/// <summary>How to get from one spot to the next.</summary>
	public sealed class Way
	{
		public Spot To;
		public bool Jump;
		public int Failures;
	}

	public readonly List<Spot> Spots = new();
	readonly Dictionary<(int, int), List<Spot>> columns = new();
	readonly PriorityQueue<Spot, float> queue = new();

	/// <summary>The size of whoever's walking.</summary>
	public float Radius = 16f, Height = 72f, JumpHeight = 44f;

	static readonly (int X, int Y)[] around = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

	static SceneTraceResult Sweep( Scene scene, Vector3 from, Vector3 to, float radius, float height )
		=> scene.Trace.Box( new BBox( new Vector3( -radius, -radius, 0f ), new Vector3( radius, radius, height ) ), from, to ).IgnoreDynamic().IgnoreKeyframed().Run();

	/// <summary>The spot at this position, or null.</summary>
	public Spot At( Vector3 position, float tolerance = 40f )
	{
		if ( !columns.TryGetValue( Column( position ), out var here ) )
			return null;
		Spot best = null;
		foreach ( var spot in here )
			if ( MathF.Abs( spot.Position.z - position.z ) < tolerance && (best is null || MathF.Abs( spot.Position.z - position.z ) < MathF.Abs( best.Position.z - position.z )) )
				best = spot;
		return best;
	}

	/// <summary>The nearest spot that can be stood on, looking a couple of steps around.</summary>
	public Spot Near( Vector3 position, float height = 60f )
	{
		Spot best = null;
		var closest = float.MaxValue;
		for ( var x = -3; x <= 3; x++ )
			for ( var y = -3; y <= 3; y++ )
				if ( At( position + new Vector3( x * Cell, y * Cell, 0f ), height ) is { } spot && spot.Position.DistanceSquared( position ) is var d && d < closest )
					(best, closest) = (spot, d);
		return best;
	}

	static (int, int) Column( Vector3 p ) => ((int)MathF.Floor( p.x / Cell ), (int)MathF.Floor( p.y / Cell ));

	Spot Add( Vector3 position )
	{
		var spot = new Spot { Number = Spots.Count, Position = position };
		Spots.Add( spot );
		if ( !columns.TryGetValue( Column( position ), out var here ) )
			columns[Column( position )] = here = new();
		here.Add( spot );
		return spot;
	}

	/// <summary>Walk outwards from somewhere a player is standing. Returns the spot they're in.</summary>
	public Spot Explore( Scene scene, Vector3 feet )
	{
		if ( At( feet ) is { } known )
			return known;
		var first = Add( feet );
		Spread( scene, [first] );
		return first;
	}

	/// <summary>Look again at the edges of what's known, nearest first, in case a way has opened.</summary>
	public void LookAgain( Scene scene, Vector3 from )
		=> Spread( scene, Spots.Where( s => s.Ways.Count < 8 ).OrderBy( s => s.Position.DistanceSquared( from ) ).Take( 600 ) );

	void Spread( Scene scene, IEnumerable<Spot> starts )
	{
		var next = new Queue<Spot>( starts );
		while ( next.TryDequeue( out var spot ) && Spots.Count < Most )
			foreach ( var (x, y) in around )
			{
				var column = Column( spot.Position );
				if ( spot.Ways.Any( w => Column( w.To.Position ) == (column.Item1 + x, column.Item2 + y) ) ) continue;
				var middle = new Vector3( (column.Item1 + x + 0.5f) * Cell, (column.Item2 + y + 0.5f) * Cell, 0f );
				if ( Reach( scene, spot.Position, middle, Step ) is { } walked ) Join( spot, walked, false );
				else if ( Reach( scene, spot.Position, middle, JumpHeight ) is { } jumped ) Join( spot, jumped, true );
			}

		void Join( Spot from, Vector3 landed, bool jump )
		{
			var to = At( landed, 12f );
			if ( to is null ) next.Enqueue( to = Add( landed ) );
			from.Ways.Add( new Way { To = to, Jump = jump } );
		}
	}

	/// <summary>Where they'd end up by going up this much, across, and down again. Null if they can't.</summary>
	Vector3? Reach( Scene scene, Vector3 from, Vector3 middle, float up )
	{
		// A little thinner than they are, so that rubbing along walls doesn't count
		var radius = Radius * 0.8f;
		var height = Height - 4f;
		if ( up > Step )
		{
			var rise = Sweep( scene, from + Vector3.Up * 2f, from + Vector3.Up * up, radius, height );
			if ( rise.Hit ) return null;
		}
		var over = middle.WithZ( from.z + up );
		var across = Sweep( scene, from + Vector3.Up * up, over, radius, height );
		if ( across.Hit || across.StartedSolid )
			return null;
		var down = Sweep( scene, over, over + Vector3.Down * (up + LongestDrop), radius, height );
		if ( !down.Hit || down.StartedSolid || down.Normal.z < 0.7f )
			return null;
		return down.EndPosition;
	}

	/// <summary>Whether the level is still the shape it was. Some games build a different one each time.</summary>
	public bool StillFits( Scene scene )
	{
		var wrong = 0;
		for ( var i = 0; i < 100; i++ )
		{
			var p = Spots[Game.Random.Int( 0, Spots.Count - 1 )].Position;
			var under = Sweep( scene, p + Vector3.Up * 20f, p + Vector3.Down * 20f, Radius * 0.7f, 8f );
			if ( !under.Hit || under.StartedSolid ) wrong++;
		}
		return wrong < 10;
	}

	/// <summary>How far everywhere is from here. Ways that have gone wrong count as longer.</summary>
	public void Measure( Spot from )
	{
		foreach ( var spot in Spots ) (spot.Far, spot.From, spot.Done) = (float.MaxValue, null, false);
		queue.Clear();
		from.Far = 0f;
		queue.Enqueue( from, 0f );
		while ( queue.TryDequeue( out var spot, out _ ) )
		{
			if ( spot.Done ) continue;
			spot.Done = true;
			foreach ( var way in spot.Ways )
			{
				var far = spot.Far + spot.Position.Distance( way.To.Position ) * (way.Jump ? 2f : 1f) * (1f + way.Failures * 2f);
				if ( far >= way.To.Far ) continue;
				(way.To.Far, way.To.From) = (far, spot);
				queue.Enqueue( way.To, far );
			}
		}
	}

	/// <summary>The way there, after <see cref="Measure"/>.</summary>
	public static void PathTo( Spot to, List<Spot> path )
	{
		path.Clear();
		for ( var spot = to; spot is not null && path.Count < Most; spot = spot.From ) path.Add( spot );
		path.Reverse();
	}

	/// <summary>
	/// Look for floor with a roof over it that can't be walked to from the start: a room with no way in,
	/// perhaps. Returns the middle of each piece. If you could step off it on to somewhere that can be walked to, it's
	/// only the top of a table or a shelf, and that doesn't count.
	/// </summary>
	public List<Vector3> ClosedOff( Scene scene )
	{
		var found = new List<Vector3>();
		if ( Spots.Count == 0 || Spots.Count >= Most )
			return found;
		var bounds = BBox.FromPoints( Spots.Select( s => s.Position ) ).Grow( Cell * 16f );
		if ( bounds.Size.x * bounds.Size.y > 40000f * Cell * Cell )
			return found;
		var top = bounds.Maxs.z + 400f;
		for ( var x = bounds.Mins.x; x < bounds.Maxs.x; x += Cell )
			for ( var y = bounds.Mins.y; y < bounds.Maxs.y; y += Cell )
			{
				var column = Column( new Vector3( x, y, 0f ) );
				var at = new Vector3( (column.Item1 + 0.5f) * Cell, (column.Item2 + 0.5f) * Cell, top );
				for ( var layer = 0; layer < 8 && at.z > bounds.Mins.z - 50f; layer++ )
				{
					var down = scene.Trace.Ray( at, at.WithZ( bounds.Mins.z - 60f ) ).IgnoreDynamic().IgnoreKeyframed().Run();
					if ( !down.Hit ) break;
					if ( !down.StartedSolid && down.Normal.z > 0.7f && Near( down.EndPosition, 30f ) is null )
					{
						var stand = Sweep( scene, down.EndPosition + Vector3.Up * 2f, down.EndPosition + Vector3.Up * 4f, Radius * 0.8f, Height - 4f );
						var roof = scene.Trace.Ray( down.EndPosition + Vector3.Up * 4f, down.EndPosition + Vector3.Up * 500f ).IgnoreDynamic().IgnoreKeyframed().Run();
						if ( !stand.Hit && !stand.StartedSolid && roof.Hit )
							found.Add( down.EndPosition );
					}
					at.z = (down.StartedSolid ? at.z : down.EndPosition.z) - 24f;
				}
			}

		var pieces = found.ToLookup( Column );
		var (seen, rooms) = (new HashSet<Vector3>(), new List<Vector3>());
		foreach ( var start in found )
		{
			if ( !seen.Add( start ) ) continue;
			var piece = new List<Vector3> { start };
			for ( var n = 0; n < piece.Count; n++ )
				foreach ( var (x, y) in around )
				{
					var (column, here) = (Column( piece[n] ), piece[n]);
					piece.AddRange( pieces[(column.Item1 + x, column.Item2 + y)].Where( p => MathF.Abs( p.z - here.z ) < 50f && seen.Add( p ) ) );
				}
			// The edge can be most of a cell further on, so a longer step may be needed to clear it
			bool StepsOff( Vector3 p ) => Enumerable.Range( 0, 16 ).Any( n => around[n % 8] is var (x, y) && Reach( scene, p, new Vector3( (Column( p ).Item1 + x * (1 + n / 8) + 0.5f) * Cell, (Column( p ).Item2 + y * (1 + n / 8) + 0.5f) * Cell, 0f ), Step ) is { } landed && At( landed ) is not null );
			if ( !piece.Any( StepsOff ) ) rooms.AddRange( piece );
		}
		return rooms;
	}
}
