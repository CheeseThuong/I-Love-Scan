/**
 * Strict Bounded-Concurrency FIFO Task Queue.
 *
 * Enforces `concurrency = 1` (strict serial processing) on Mobile devices so
 * batch uploads, OCR, and PDF exports never allocate multiple 12MP WASM/Canvas
 * buffers concurrently and trigger Safari iOS / low-RAM Android OOM crashes.
 */
export class TaskQueue {
  private readonly concurrency: number;
  private running = 0;
  private peakRunning = 0;
  private readonly queue: Array<() => void> = [];

  constructor(concurrency = 1) {
    this.concurrency = Math.max(1, Math.floor(concurrency));
  }

  get activeCount(): number {
    return this.running;
  }

  get pendingCount(): number {
    return this.queue.length;
  }

  get maxConcurrentObserved(): number {
    return this.peakRunning;
  }

  enqueue<T>(task: () => Promise<T>): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const run = () => {
        this.running++;
        if (this.running > this.peakRunning) {
          this.peakRunning = this.running;
        }
        Promise.resolve()
          .then(task)
          .then(resolve, reject)
          .finally(() => {
            this.running--;
            const next = this.queue.shift();
            if (next) next();
          });
      };

      if (this.running < this.concurrency) {
        run();
      } else {
        this.queue.push(run);
      }
    });
  }
}

