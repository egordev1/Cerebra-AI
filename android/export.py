import struct, zipfile
for name,count,total in [('mini',65,1189248),('core',77,5134336)]:
    with zipfile.ZipFile('lab/'+name+'.pt') as z, open('assets/'+name+'.bin','wb') as out:
        assert z.read(name+'/byteorder')==b'little'
        for i in range(count):
            buf=z.read(name+'/data/'+str(i))
            out.write(struct.pack('>I',len(buf)//4))
            out.write(buf)
        assert out.tell()==4*(total+count)
