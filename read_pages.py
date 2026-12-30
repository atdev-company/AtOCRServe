"""Sends page images to the running server and saves their text.
    python read_pages.py page.png                       prints the text
    python read_pages.py <folder> --out texts           one .md per image, 512 requests in flight, prints pages per second"""
import argparse, asyncio, base64, time
from pathlib import Path
import aiohttp
ap = argparse.ArgumentParser(); ap.add_argument('path'); ap.add_argument('--out', default='texts'); ap.add_argument('--url', default='http://127.0.0.1:8300'); ap.add_argument('--conc', type=int, default=512); ap.add_argument('--max_tokens', type=int, default=4096)
a = ap.parse_args(); src = Path(a.path); prompt = (Path(__file__).resolve().parent / 'prompt.txt').read_text(); KIND = {'.png': 'png', '.jpg': 'jpeg', '.jpeg': 'jpeg'}
files = [src] if src.is_file() else sorted(f for f in src.rglob('*') if f.suffix.lower() in KIND)


async def main():
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None)) as ses:
        async def one(f):
            async with sem:
                img = f'data:image/{KIND[f.suffix.lower()]};base64,' + base64.b64encode(f.read_bytes()).decode()
                body = dict(model='m', temperature=0, max_tokens=a.max_tokens, messages=[dict(role='user', content=[dict(type='image_url', image_url=dict(url=img)), dict(type='text', text=prompt)])])
                async with ses.post(a.url + '/v1/chat/completions', json=body) as r:
                    if r.status != 200: print(f, r.status, (await r.text())[:300]); return None
                    return (await r.json())['choices'][0]['message']['content']
        t = time.perf_counter(); texts = await asyncio.gather(*map(one, files)); t = time.perf_counter() - t
    if src.is_file(): print(texts[0]); return
    for f, x in zip(files, texts):
        if x is not None: o = Path(a.out) / f.relative_to(src).with_suffix('.md'); o.parent.mkdir(parents=True, exist_ok=True); o.write_text(x)
    print(f'{sum(x is not None for x in texts)} of {len(files)} pages in {t:.1f} s, {len(files) / t:.1f} pages/s')
asyncio.run(main())
