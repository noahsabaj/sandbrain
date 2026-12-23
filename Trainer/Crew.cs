using System;
using System.Diagnostics;
using System.Threading;

namespace Sandbrain;

/// <summary>Fast random numbers, one per thread or arena.</summary>
public struct Rng
{
	ulong s;
	public Rng( ulong seed ) { s = seed * 0x9E3779B97F4A7C15UL + 0x1234567; Next(); Next(); }
	public ulong Next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
	public float Float() => (Next() >> 40) * (1f / (1 << 24));
	public float Range( float a, float b ) => a + (b - a) * Float();
	public int Int( int n ) => (int)(Next() >> 33) % n;
}

/// <summary>
/// A fixed team of threads. Handing out each job costs about a microsecond, where Parallel.For's cost
/// would add up over the many tiny steps in training. Work is shared out by a counter, because the
/// Mac's cores aren't all equally fast, and nobody waits for a thread that hasn't woken up yet.
/// </summary>
public sealed class Crew : IDisposable
{
	/// <summary>One lot of work. Anybody who turns up late finds there's none left in it.</summary>
	sealed class Batch
	{
		public Action<int, int> Job;
		public int Items, Next, Left;

		public void Take( int worker )
		{
			for ( int i; (i = Interlocked.Increment( ref Next ) - 1) < Items; )
			{
				Job( worker, i );
				Interlocked.Decrement( ref Left );
			}
		}
	}

	public readonly int Size;
	readonly object gate = new();
	readonly bool eager;
	volatile Batch current;
	volatile bool finished;
	int asleep;

	/// <param name="eager">Keep the threads awake between jobs, however long it is. It uses all of their cores the whole time.</param>
	public Crew( int size, bool eager = true )
	{
		Size = size;
		this.eager = eager;
		for ( var i = 1; i < size; i++ )
		{
			var worker = i;
			new Thread( () => Work( worker ) ) { IsBackground = true }.Start();
		}
	}

	/// <summary>Call job( worker, item ) for every item, and wait for them all.</summary>
	public void Run( int count, Action<int, int> work )
	{
		var batch = new Batch { Job = work, Items = count, Left = count };
		if ( count > 1 )
		{
			current = batch;
			Interlocked.MemoryBarrier();
			if ( Volatile.Read( ref asleep ) > 0 ) lock ( gate ) Monitor.PulseAll( gate );
		}
		batch.Take( 0 );
		var spin = new SpinWait();
		while ( Volatile.Read( ref batch.Left ) > 0 ) spin.SpinOnce( -1 );
	}

	public void Dispose()
	{
		finished = true;
		lock ( gate ) Monitor.PulseAll( gate );
	}

	void Work( int worker )
	{
		Batch seen = null;
		while ( !finished )
		{
			// The next job usually comes within microseconds, so it's worth staying up for a while
			var since = Stopwatch.GetTimestamp();
			var spin = new SpinWait();
			while ( current == seen && !finished )
			{
				if ( eager || Stopwatch.GetElapsedTime( since ).TotalMicroseconds < 200 )
				{
					spin.SpinOnce( -1 );
					continue;
				}
				lock ( gate )
				{
					Interlocked.Increment( ref asleep );
					if ( current == seen && !finished ) Monitor.Wait( gate );
					Interlocked.Decrement( ref asleep );
				}
			}
			seen = current;
			seen?.Take( worker );
		}
	}
}
