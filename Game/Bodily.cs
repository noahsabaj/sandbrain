using System;
using System.Collections.Generic;
using Sandbox;

namespace Sandbrain;

/// <summary>
/// Sight, as a coarse picture: how near everything is in each direction, and what kind of thing it is. It's
/// finest straight ahead, like a real eye, and what's behind them or round a corner isn't in it.
/// </summary>
public sealed class Eyes
{
	/// <summary>How many directions across and down.</summary>
	public int Across { get; init; } = 15;
	public int Down { get; init; } = 5;

	/// <summary>How far round they can see, in degrees, and how far away.</summary>
	public float Width { get; init; } = 130f;
	public float Height { get; init; } = 60f;
	public float Range { get; init; } = 1500f;

	/// <summary>Tags of things they can tell apart. Everything else is just something in the way.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>
	/// See colours instead of being told what things are. Then the picture has red, green and blue in place of the kinds, and
	/// they have to learn what a door looks like. Paint things with <see cref="Painted"/> if they've no colour of their own.
	/// </summary>
	public bool Colours { get; init; }

	/// <summary>The last picture: for each direction, how near the first thing is, then how near each kind is. 0 is nothing, 1 is touching.</summary>
	public float[] Picture { get; private set; } = [];

	Vector3[] directions, ways;
	float[] yaws, pitches, far;
	int[] whose;
	Color[] shades;
	float scale, edge;
	readonly List<(GameObject Thing, int Kind, float Height, int At, float Near)> noticed = new();
	readonly List<Vector3> middles = new();
	Vector3[] places = [];
	GameObject[] things = [];
	bool[] clear = [];

	// What's known about the things in the level that don't move: a bit for each kind. It's looked up again after a while, in case it's changed
	(int Kinds, double Until)[] known = [];
	(Surroundings Place, int Learned) knownFor;

	/// <summary>Which kinds of thing something is, a bit for each.</summary>
	int KindsAt( Surroundings place, int which )
	{
		var kinds = 0;
		if ( place.ThingAt( which ) is { } thing && thing.IsValid() )
			for ( var n = 0; n < Kinds.Length; n++ ) if ( thing.Tags.Has( Kinds[n] ) ) kinds |= 1 << n;
		if ( which >= 0 )
		{
			if ( which >= known.Length ) Array.Resize( ref known, which * 2 + 16 );
			known[which] = (kinds, place.Now + 1);
		}
		return kinds;
	}

	/// <summary>What each direction holds.</summary>
	public int Layers => 1 + (Colours ? 3 : Kinds.Length);

	static float Bend( float x ) => x * (0.45f + 0.55f * x * x);

	void Prepare()
	{
		Picture = new float[Across * Down * Layers];
		(yaws, pitches) = (new float[Across], new float[Down]);
		for ( var x = 0; x < Across; x++ ) yaws[x] = Bend( 1f - (x + 0.5f) / Across * 2f ) * Width * 0.5f;
		for ( var y = 0; y < Down; y++ ) pitches[y] = Bend( (y + 0.5f) / Down * 2f - 1f ) * Height * 0.5f;
		directions = new Vector3[Across * Down];
		for ( var y = 0; y < Down; y++ )
			for ( var x = 0; x < Across; x++ )
				directions[y * Across + x] = new Angles( pitches[y], yaws[x], 0f ).Forward;
		(ways, far, whose) = (new Vector3[directions.Length], new float[directions.Length], new int[directions.Length]);
		shades = new Color[directions.Length];
		scale = 1f / MathF.Log( 1f + Range / 60f );
		edge = MathF.Cos( MathF.Min( Width * 0.5f, 180f ) * (MathF.PI / 180f) );
	}

	/// <summary>How near something is, from 0 at the edge of sight to 1.</summary>
	float Nearness( float distance ) => distance >= Range ? 0f : MathF.Max( 0f, 1f - MathF.Log( 1f + distance / 60f ) * scale );

	/// <summary>Look around, and add what's seen to somebody's senses.</summary>
	/// <param name="eye">Where the eyes are, and which way they're facing.</param>
	/// <param name="self">Whoever's looking, so that they don't see themselves.</param>
	public void Look( Senses see, Scene scene, Transform eye, GameObject self )
	{
		if ( directions is null ) Prepare();
		Array.Clear( Picture );
		var place = scene.GetSystem<Surroundings>();
		var (ahead, left, up) = (eye.Rotation.Forward, eye.Rotation.Left, eye.Rotation.Up);
		for ( var i = 0; i < ways.Length; i++ ) ways[i] = ahead * directions[i].x + left * directions[i].y + up * directions[i].z;

		place.LookAround( eye.Position, ways, Range, self, far, whose );
		if ( Colours )
		{
			for ( var i = 0; i < ways.Length; i++ ) shades[i] = place.ColorAt( whose[i] );
			foreach ( var painted in place.Bodies )
				if ( painted.GameObject != self && painted.WorldPosition.DistanceSquared( eye.Position ) < Range * Range )
					new Painted.Outline( painted, eye.Position ).Draw( ways, far, shades );
			for ( var i = 0; i < ways.Length; i++ )
			{
				if ( far[i] > Range ) continue;

				// Things fade into the dark with distance
				var near = Nearness( far[i] );
				var light = 0.3f + 0.7f * near;
				var color = shades[i];
				var spot = Picture.AsSpan( i * 4, 4 );
				(spot[0], spot[1], spot[2], spot[3]) = (near, color.r * light, color.g * light, color.b * light);
			}
			see.Add( Picture );
			return;
		}

		if ( knownFor != (place, place.Learned) ) Array.Clear( known );
		knownFor = (place, place.Learned);
		var (layers, now) = (Layers, place.Now);
		for ( var i = 0; i < ways.Length; i++ )
		{
			if ( far[i] > Range ) continue;
			var (near, which) = (Nearness( far[i] ), whose[i]);
			Picture[i * layers] = near;
			var kinds = (uint)which < (uint)known.Length && now < known[which].Until ? known[which].Kinds : KindsAt( place, which );
			for ( var k = 0; kinds != 0; k++, kinds >>= 1 )
				if ( (kinds & 1) != 0 ) Picture[i * layers + 1 + k] = near;
		}

		// Something small or far away can fall between those directions, so things that matter are looked for as well
		noticed.Clear();
		for ( var k = 0; k < Kinds.Length; k++ )
			foreach ( var one in place.Tagged( Kinds[k] ) )
			{
				var towards = one.Middle - eye.Position;
				var square = towards.LengthSquared;
				if ( square > Range * Range || square < 1f ) continue;
				var (forwards, across) = (towards.Dot( ahead ), towards.Dot( left ));
				var level = MathF.Sqrt( forwards * forwards + across * across );
				if ( forwards < level * edge ) continue;
				var pitch = MathF.Atan2( -towards.Dot( up ), level ) * (180f / MathF.PI);
				if ( MathF.Abs( pitch ) > Height * 0.5f + 20f ) continue;
				var thing = one.Thing;
				if ( thing == self || self.IsAncestor( thing ) || thing.IsAncestor( self ) ) continue;
				var yaw = MathF.Atan2( across, forwards ) * (180f / MathF.PI);
				if ( noticed.Count == places.Length ) (places, things, clear) = (new Vector3[places.Length * 2 + 16], new GameObject[places.Length * 2 + 16], new bool[places.Length * 2 + 16]);
				noticed.Add( (thing, k, one.Height, (Closest( pitches, pitch ) * Across + Closest( yaws, yaw )) * layers, Nearness( MathF.Sqrt( square ) )) );
				middles.Add( one.Middle );
			}

		// Any of it that shows will do, so if its middle doesn't, its top might. It may be solid itself, so stopping just short of it is as
		// good as getting there
		for ( var part = 0; part < 2 && noticed.Count > 0; part++ )
		{
			var n = noticed.Count;
			for ( var i = 0; i < n; i++ )
			{
				var spot = middles[i] + Vector3.Up * noticed[i].Height * 0.38f * part;
				(places[i], things[i]) = (spot + (eye.Position - spot).Normal * 24f, noticed[i].Thing);
			}
			place.Clear( eye.Position, places.AsSpan( 0, n ), things.AsSpan( 0, n ), self, clear );
			var unseen = 0;
			for ( var i = 0; i < n; i++ )
			{
				var (_, kind, _, at, near) = noticed[i];
				if ( !clear[i] )
				{
					(noticed[unseen], middles[unseen++]) = (noticed[i], middles[i]);
					continue;
				}
				Picture[at] = MathF.Max( Picture[at], near );
				Picture[at + 1 + kind] = MathF.Max( Picture[at + 1 + kind], near );
			}
			noticed.RemoveRange( unseen, n - unseen );
			middles.RemoveRange( unseen, n - unseen );
		}
		middles.Clear();
		see.Add( Picture );
	}

	static int Closest( float[] all, float x )
	{
		var best = 0;
		for ( var i = 1; i < all.Length; i++ ) if ( MathF.Abs( all[i] - x ) < MathF.Abs( all[best] - x ) ) best = i;
		return best;
	}
}

/// <summary>
/// Knowing who's near: where the closest few are, as seen from here, and how they're moving compared with whoever's looking. It's only
/// a handful of numbers, so it's quick to learn from, and <see cref="Eyes"/> don't say how things are moving. It's for people who have to
/// get past each other, cars in traffic, or anybody chasing or being chased.
/// </summary>
public sealed class Nearby
{
	/// <summary>Tags of who to look out for.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>How many of them they can keep track of at once, and from how far away.</summary>
	public int Most { get; init; } = 3;
	public float Range { get; init; } = 800f;

	/// <summary>Whether they know about those they couldn't see from here, such as somebody behind a wall. They always know what's behind them.</summary>
	public bool ThroughWalls { get; init; }

	readonly List<(float Far, int Kind, Surroundings.Marked Who)> near = new();

	/// <summary>Add the closest ones to somebody's senses, nearest first.</summary>
	/// <param name="eye">Where they are, and which way they're facing.</param>
	/// <param name="moving">How they're moving themselves.</param>
	public void Look( Senses see, Scene scene, Transform eye, Vector3 moving, GameObject self )
	{
		var place = scene.GetSystem<Surroundings>();
		near.Clear();
		for ( var k = 0; k < Kinds.Length; k++ )
			foreach ( var one in place.Tagged( Kinds[k] ) )
				if ( one.Middle.Distance( eye.Position ) is var far && far < Range && one.Thing != self && !self.IsAncestor( one.Thing ) && !one.Thing.IsAncestor( self ) ) near.Add( (far, k, one) );
		near.Sort( static ( a, b ) => a.Far.CompareTo( b.Far ) );

		var (ahead, left, found) = (eye.Rotation.Forward.WithZ( 0f ).Normal, eye.Rotation.Left.WithZ( 0f ).Normal, 0);
		foreach ( var (_, kind, who) in near )
		{
			if ( found == Most ) break;
			if ( !ThroughWalls && !place.Clear( eye.Position, who.Middle, self, who.Thing ) ) continue;
			var (away, going) = (who.Middle - eye.Position, who.Moving - moving);
			Say( true, away.Dot( ahead ), away.Dot( left ), going.Dot( ahead ), going.Dot( left ), kind );
			found++;
		}

		// Nobody is as good as somebody a long way off
		for ( ; found < Most; found++ ) Say( false, Range, 0f, 0f, 0f, -1 );

		void Say( bool there, float forwards, float across, float closing, float passing, int kind )
		{
			see.Add( there );
			see.Add( forwards );
			see.Add( across );
			see.Add( closing );
			see.Add( passing );
			for ( var k = 0; k < Kinds.Length && Kinds.Length > 1; k++ ) see.Add( k == kind );
		}
	}
}

/// <summary>What colour something looks to those who see in colour. Without one, it's the tint of its model.</summary>
public sealed class Painted : Component
{
	[Property] public Color Color { get; set; } = Color.White;

	/// <summary>
	/// How wide and tall somebody is, if they should be seen and felt without having a collider. Physics takes a while over
	/// anything that moves, so practice goes several times faster if characters don't need one.
	/// </summary>
	[Property]
	public Vector2 Body
	{
		get => body;
		set
		{
			if ( body == value ) return;
			body = value;
			Tell();
		}
	}
	Vector2 body;
	bool told, here;

	/// <summary>Those who can be seen without a collider are kept in a list, because there are few of them and they're looked for often.</summary>
	void Tell()
	{
		var there = here && body.x > 0f;
		if ( there == told || Scene?.GetSystem<Surroundings>() is not { } place ) return;
		told = there;
		if ( there ) place.Bodies.Add( this );
		else place.Bodies.Remove( this );
	}
	protected override void OnEnabled() { here = true; Tell(); }
	protected override void OnDisabled() { here = false; Tell(); }

	/// <summary>Where somebody is and how big, found out once for all the directions they might be seen in.</summary>
	internal readonly struct Outline
	{
		readonly float x, y, bottom, top, c;
		public readonly Color Color;

		public Outline( Painted who, Vector3 from )
		{
			var (feet, radius) = (who.WorldPosition, who.body.x * 0.5f);
			(x, y, bottom, top) = (from.x - feet.x, from.y - feet.y, feet.z - from.z, feet.z + who.body.y - from.z);
			c = x * x + y * y - radius * radius;
			Color = who.Color;
		}

		/// <summary>Put them in front of whatever's behind them.</summary>
		/// <param name="ways">The directions somebody's looking in.</param>
		/// <param name="far">How far it is to the first thing in each.</param>
		public void Draw( ReadOnlySpan<Vector3> ways, float[] far, Color[] shades )
		{
			for ( var i = 0; i < ways.Length; i++ )
			{
				var way = ways[i];
				var b = x * way.x + y * way.y;
				if ( b > 0f ) continue;
				var a = way.x * way.x + way.y * way.y;
				var d = b * b - a * c;
				if ( d < 0f || a < 1e-6f ) continue;
				var t = MathF.Max( 0f, (-b - MathF.Sqrt( d )) / a );
				var height = way.z * t;
				if ( height >= bottom && height <= top && t < far[i] ) (far[i], shades[i]) = (t, Color);
			}
		}
	}

	/// <summary>The colour of something, or grey if there's no telling.</summary>
	public static Color Look( GameObject thing )
	{
		if ( !thing.IsValid() ) return Color.Gray;
		return thing.Components.Get<Painted>( FindMode.Enabled | FindMode.InSelf | FindMode.InAncestors ) is { } painted ? painted.Color
			: thing.Components.Get<ModelRenderer>() is { } model ? model.Tint : Color.Gray;
	}
}

/// <summary>
/// Hearing: how loud it is in each direction, for each kind of sound. Sounds are quieter through walls. Games without
/// a window have no real sound, so say when something makes a noise with <see cref="Noises.Make"/>.
/// </summary>
public sealed class Ears
{
	const int Directions = 8;

	/// <summary>Kinds of sound they can tell apart. Anything else they hear is just a noise.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>How loud it was in each of eight directions, going left from straight ahead: any noise, then each kind.</summary>
	public float[] Heard { get; private set; } = [];

	public void Listen( Senses see, Scene scene, Transform head, GameObject self )
	{
		var layers = 1 + Kinds.Length;
		if ( Heard.Length == 0 ) Heard = new float[Directions * layers];
		Array.Clear( Heard );
		foreach ( var sound in scene.GetSystem<Noises>().Recent )
		{
			if ( sound.By == self || sound.HeardBy?.Invoke( self ) == false ) continue;
			var towards = sound.Position - head.Position;
			var distance = towards.Length;
			if ( distance > sound.Loudness ) continue;
			// Through a wall it sounds twice as far away
			if ( !scene.GetSystem<Surroundings>().Clear( head.Position, sound.Position + Vector3.Up * 20f, self, sound.By ) ) distance *= 2f;
			var loud = (1f - distance / sound.Loudness) * MathF.Exp( -sound.Since / 0.4f );
			if ( loud <= 0f ) continue;

			// Shared between the two nearest directions, so it can tell quite closely where it came from
			var turn = ((head.Rotation.Inverse * towards).EulerAngles.yaw + 360f) % 360f / 360f * Directions;
			var first = (int)turn;
			var kind = Array.IndexOf( Kinds, sound.Kind );
			for ( var side = 0; side < 2; side++ )
			{
				var (direction, share) = ((first + side) % Directions, side == 0 ? 1f - (turn - first) : turn - first);
				Heard[direction * layers] = MathF.Max( Heard[direction * layers], loud * share );
				if ( kind >= 0 ) Heard[direction * layers + 1 + kind] = MathF.Max( Heard[direction * layers + 1 + kind], loud * share );
			}
		}
		see.Add( Heard );
	}
}

/// <summary>Keeps the last second or so of noises.</summary>
public sealed class Noises : GameObjectSystem<Noises>
{
	internal sealed class Sound
	{
		public Vector3 Position;
		public float Loudness, Since, Lasts;
		public string Kind;
		public GameObject By;

		/// <summary>What it's made of. See <see cref="Acoustics"/>.</summary>
		public float[] Bands;
		public Func<GameObject, bool> HeardBy;
	}
	internal readonly List<Sound> Recent = new();

	public Noises( Scene scene ) : base( scene ) => Listen( Stage.StartFixedUpdate, -1, Fade, "Noises" );

	/// <summary>Something made a noise.</summary>
	/// <param name="loudness">How far away it can just be heard.</param>
	/// <param name="kind">What it sounds like, such as "footstep", for those who can tell.</param>
	/// <param name="by">Whoever made it. They don't take notice of their own.</param>
	/// <param name="bands">What it's really made of, for those with <see cref="RawEars"/>. If you don't say, it's a dull thud.</param>
	/// <param name="seconds">How long it goes on.</param>
	/// <param name="heardBy">Who can hear it, if it isn't everybody. For finding out what difference it makes.</param>
	public static void Make( Scene scene, Vector3 position, float loudness, string kind = "", GameObject by = null, float[] bands = null, float seconds = 0.08f, Func<GameObject, bool> heardBy = null )
		=> scene.GetSystem<Noises>().Recent.Add( new Sound { Position = position, Loudness = loudness, Kind = kind, By = by, Bands = bands ?? Acoustics.Burst( loudness, 250f, 1.5f ), Lasts = seconds, HeardBy = heardBy } );

	/// <summary>
	/// How far a sound has to come to get from one place to another, and how much is in the way: 0 for nothing, 1 for a wall.
	/// If it isn't set, sound goes in a straight line. Set it if you know the way round, because voices come through doors.
	/// </summary>
	public Func<Vector3, Vector3, (float Distance, float Walls)> Route;

	void Fade()
	{
		foreach ( var sound in Recent ) sound.Since += Time.Delta;
		Recent.RemoveAll( s => s.Since > 1.5f );
	}
}

/// <summary>A <see cref="Throat"/> in the world, so that others can hear it.</summary>
public sealed class Mouth
{
	public Throat Throat { get; init; } = new();

	/// <summary>Changes what others hear, for finding out what it means to them. Its owner hears themselves as usual.</summary>
	public Action<float[]> Garble;

	/// <summary>Who hears the garbled version. Everybody else hears it as it is.</summary>
	public Func<GameObject, bool> GarbledFor = _ => true;

	const float Piece = 0.1f;
	readonly float[] sum = new float[Acoustics.Bands], piece = new float[Acoustics.Bands];
	float gathered;
	int heard;

	/// <summary>Call this every physics tick. The sound goes out a tenth of a second at a time.</summary>
	public void Step( Scene scene, Vector3 mouth, GameObject self )
	{
		Throat.Step( Time.Delta );
		gathered += Time.Delta;

		// Listening in twice for each piece is enough to catch it changing
		if ( gathered < Piece * (heard + 1) * 0.5f - 0.0001f ) return;
		Throat.Sound( piece );
		for ( var b = 0; b < sum.Length; b++ ) sum[b] += piece[b] * 0.5f;
		if ( ++heard < 2 ) return;
		heard = 0;
		gathered -= Piece;
		var reach = 0f;
		foreach ( var x in sum ) reach += x;
		if ( reach > 100f )
		{
			void Say( float[] said, Func<GameObject, bool> to ) => Noises.Make( scene, mouth, MathF.Sqrt( reach ), "voice", self, said, Piece, to );
			var garbled = sum.AsSpan().ToArray();
			Garble?.Invoke( garbled );
			Say( sum.AsSpan().ToArray(), Garble is null ? null : who => who == self || !GarbledFor( who ) );
			if ( Garble is not null ) Say( garbled, who => who != self && GarbledFor( who ) );
		}
		Array.Clear( sum );
	}

	public void Hush() { Throat.Relax(); Array.Clear( sum ); }
}

/// <summary>
/// Hearing as it really is: two ears, and how loud each pitch is in each of them. Nothing says what a sound is or where it
/// came from. Everything arrives mixed together, their own voice included, and they have to make sense of it.
/// </summary>
public sealed class RawEars
{
	/// <summary>How many moments they hear between one decision and the next.</summary>
	public int Moments { get; init; } = 2;

	/// <summary>How long that is altogether. It should be the time between their decisions.</summary>
	public float Seconds { get; init; } = 0.2f;

	/// <summary>How much hiss there always is. Anything quieter than this is lost in it.</summary>
	public float Hiss { get; init; } = 0.4f;

	/// <summary>How loud each pitch was: for each moment, the left ear from low to high, and then the right.</summary>
	public float[] Heard { get; private set; } = [];
	readonly Dictionary<GameObject, (float Distance, float Walls)> ways = new();

	public void Listen( Senses see, Scene scene, Transform head, GameObject self )
	{
		const int bands = Acoustics.Bands;
		if ( Heard.Length == 0 ) Heard = new float[Moments * 2 * bands];
		Array.Clear( Heard );
		var noises = scene.GetSystem<Noises>();
		var moment = Seconds / Moments;
		ways.Clear();
		foreach ( var sound in noises.Recent )
		{
			// It began this long ago, and went on for a while
			var (began, ended) = (sound.Since, sound.Since - sound.Lasts);
			if ( ended >= Seconds || sound.Bands is null || sound.HeardBy?.Invoke( self ) == false ) continue;

			var mine = sound.By == self;
			var towards = sound.Position - head.Position;
			if ( !mine && towards.LengthSquared > sound.Loudness * sound.Loudness * 4f ) continue;

			// Everything somebody does comes from about the same place, so it takes about the same way here
			(float Distance, float Walls) way = default;
			var known = !mine && sound.By is not null && ways.TryGetValue( sound.By, out way );
			var (distance, walls) = mine ? (120f, 0f) : known ? way : noises.Route is { } route ? route( sound.Position, head.Position )
				: (towards.Length, scene.GetSystem<Surroundings>().Clear( head.Position, sound.Position + Vector3.Up * 20f, self, sound.By ) ? 0f : 1f);
			if ( !mine && !known && sound.By is not null ) ways[sound.By] = (distance, walls);
			var local = head.Rotation.Inverse * towards.Normal;
			for ( var m = 0; m < Moments; m++ )
			{
				// Moments run from the oldest to the latest
				var (from, to) = (Seconds - m * moment, Seconds - (m + 1) * moment);
				var share = (MathF.Min( began, from ) - MathF.Max( ended, to )) / moment;
				if ( share <= 0f ) continue;
				var ears = Heard.AsSpan( m * 2 * bands, 2 * bands );
				Acoustics.Reach( sound.Bands, distance, walls, mine ? 0f : local.x, mine ? 0f : local.y, ears[..bands], ears[bands..], MathF.Min( share, 1f ) );
			}
		}
		for ( var i = 0; i < Heard.Length; i++ )
			Heard[i] = Acoustics.Loudness( Heard[i] + Hiss * Game.Random.Float() );
		see.Add( Heard );
	}
}

/// <summary>Touch: what's pressing against them on each side, the ground underneath, and knocks.</summary>
public sealed class Skin
{
	const int Sides = 8;

	/// <summary>Tags of things they can tell by touch.</summary>
	public string[] Kinds { get; init; } = [];

	/// <summary>How wide and tall they are.</summary>
	public float Radius { get; init; } = 16f;
	public float Height { get; init; } = 72f;

	/// <summary>What was touching each side, going left from the front: anything, then each kind.</summary>
	public float[] Felt { get; private set; } = [];

	Vector3 knock, lastVelocity;

	/// <summary>Something hit them, from this direction and this hard. 1 is as hard as it gets.</summary>
	public void Hit( Vector3 from, float strength ) => knock += from.Normal * strength;

	public void Feel( Senses see, Scene scene, Transform body, Vector3 velocity, GameObject self )
	{
		var layers = 1 + Kinds.Length;
		if ( Felt.Length == 0 ) Felt = new float[Sides * layers];
		Array.Clear( Felt );
		var turn = Rotation.FromYaw( body.Rotation.Yaw() );
		var middle = body.Position + Vector3.Up * Height * 0.5f;
		var place = scene.GetSystem<Surroundings>();

		// With nothing near enough to touch, there's nothing to feel for. Otherwise it's low enough to catch a table as well as a wall
		if ( place.Room( middle, Radius + 7f ) <= Radius + 6f )
		{
			Span<Vector3> ways = stackalloc Vector3[Sides];
			Span<float> far = stackalloc float[Sides];
			Span<int> whose = stackalloc int[Sides];
			for ( var side = 0; side < Sides; side++ ) ways[side] = turn * Rotation.FromYaw( side * 360f / Sides ).Forward;
			place.LookAround( body.Position + Vector3.Up * Height * 0.4f, ways, Radius + 6f, self, far, whose );
			for ( var side = 0; side < Sides; side++ )
			{
				if ( far[side] > Radius + 6f ) continue;
				Felt[side * layers] = 1f;
				var touched = place.ThingAt( whose[side] );
				for ( var k = 0; k < Kinds.Length; k++ )
					if ( touched.IsValid() && touched.Tags.Has( Kinds[k] ) ) Felt[side * layers + 1 + k] = 1f;
			}
		}
		foreach ( var painted in place.Bodies )
		{
			if ( painted.GameObject == self ) continue;
			var towards = painted.WorldPosition - body.Position;
			if ( towards.WithZ( 0f ).Length > Radius + painted.Body.x * 0.5f + 6f || MathF.Abs( towards.z ) > Height ) continue;
			var side = (int)MathF.Round( ((turn.Inverse * towards).EulerAngles.yaw + 360f) % 360f / 360f * Sides ) % Sides;
			Felt[side * layers] = 1f;
		}
		see.Add( Felt );

		// Whether they're standing on something, and which way it slopes
		var (standing, slope) = (true, Vector3.Zero);
		if ( !place.Level( body.Position, Radius * 0.7f ) )
		{
			var ground = scene.Trace.Sphere( Radius * 0.5f, body.Position + Vector3.Up * Radius, body.Position + Vector3.Down * 6f ).IgnoreGameObjectHierarchy( self ).Run();
			(standing, slope) = (ground.Hit, ground.Hit ? turn.Inverse * ground.Normal.WithZ( 0f ) : Vector3.Zero);
		}
		see.Add( standing );
		see.Add( slope );

		// How they're moving, and any sudden change to it, such as walking into something
		see.Add( turn.Inverse * velocity * 0.005f );
		see.Add( turn.Inverse * (velocity - lastVelocity) * 0.005f );
		see.Add( turn.Inverse * knock );
		(lastVelocity, knock) = (velocity, Vector3.Zero);
	}
}
