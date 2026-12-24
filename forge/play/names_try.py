import asyncio,json,sys
from env import *
async def main():
    async with Browser(sys.argv[1],8913) as b:
        for a,l in (('a005','Link:Wren'),('a007',''),('a009',''),('a006','Link:Book'),('a003',''),('a000','Link:My L'),('a001','Link:Cla'),('a018','')):
            r=await Run(b,a,3).open(); m=await r.start('x'); m.prompt()
            if l:
                await r.act(('act',{'steps':[{'op':'click','target_label':next((c for c in m.listed if c.startswith(l)),m.listed[2])}]})); m.prompt()
            print(a,[ascii(c) for c in m.listed if '(' in c][:9], r.errors)
asyncio.run(main())
