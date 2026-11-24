from discord.ext import commands


class GeneralCommands(commands.Cog):
    def __init__(self, bot):
        self.bot = bot

    @commands.command(name="ping")
    async def ping(self, ctx):
        await ctx.send(f"Pong! 🏓 {ctx.author.display_name}")

    @commands.command(name="hello")
    async def hello(self, ctx):
        await ctx.send(f"Hello! 👋 {ctx.author.display_name}")


async def setup(bot: commands.Bot):
    await bot.add_cog(GeneralCommands(bot))
