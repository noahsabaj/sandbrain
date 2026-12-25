using System;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using System.Threading;

namespace Sandbrain;

/// <summary>
/// A fixed team of threads. Handing out each job costs about a microsecond, where Parallel.For's cost
/// would add up over the many tiny steps in training. Work is shared out by a counter, because the
/// cores in a computer aren't all equally fast, and nobody waits for a thread that hasn't woken up yet.
/// </summary>
public sealed class Crew : IDisposable
{
	/// <summary>One lot of work. Anybody who turns up late finds there's none left in it.</summary>
	sealed class Batch
	{
		public Action<int, int> Job;
		public int Items, Next, Left;
		public ExceptionDispatchInfo Wrong;

		public void Take( int worker )
		{
			for ( int i; (i = Interlocked.Increment( ref Next ) - 1) < Items; )
			{
				try { Job( worker, i ); }
				catch ( Exception e ) { Wrong = ExceptionDispatchInfo.Capture( e ); }
				Interlocked.Decrement( ref Left );
			}
		}
	}

	public readonly int Size;
	readonly object gate = new();
	volatile Batch current;
	volatile bool finished;
	int asleep;

	public Crew( int size )
	{
		Size = size;
		for ( var i = 1; i < size; i++ )
		{
			var worker = i;
			new Thread( () => Work( worker ) ) { IsBackground = true }.Start();
		}
	}

	/// <summary>Call job( worker, item ) for every item, and wait for them all. If anything goes wrong with one, it's thrown here.</summary>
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
		batch.Wrong?.Throw();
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
			// The next job usually comes within microseconds, so it's worth staying up for a moment. But not for longer. Something else could be
			// using the core, and it might be one of us, with everybody waiting for it
			var since = Stopwatch.GetTimestamp();
			var spin = new SpinWait();
			while ( current == seen && !finished )
			{
				if ( Stopwatch.GetElapsedTime( since ).TotalMicroseconds < 50 )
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
